# cython: language_level=3
"""Liveness analysis over the arena IR.

Liveness over the non-SSA arena form (size-1 temp reads/writes are explicit
OPX_GET / OPX_SET; there are no phis). It computes, for every basic block:

* a live-out bitset over temp ids. Live-in is the result of the backward transfer.
* ``target_live`` for temp stores, used by coalescing and dead-store elimination.
  Interference construction replays the block transfers from the converged
  ``live_out`` instead of storing a full bitset at every statement.
* ``array_kill`` per OPX_SET and ``array_defs_out`` per block.

Semantics:

* Uses of a statement = every temp *read* anywhere in the operand tree
  (OPX_GET of a temp place, plus temps read in a dynamic block/index subtree).
  The OPX_SET *target* temp is a def, not a use.
* Def = the OPX_SET target temp when it is a size-1 (scalar) temp.
* array_defs = the OPX_SET target when it is a size>1 (array) temp.
* A read of any element makes the array live. With dead-store elimination,
  a store kills whole-array liveness if it is the first write on every path.
  The live-out filter drops written arrays until they occur in ``array_defs_out``.
  Reads of a never-written array see the original -1.0 padding.
* Size-0 temps are treated as ordinary temps for use-gen (a read makes them
  live) but are never defs/array_defs; they are filtered out at allocation time.
* With dead-store elimination, a dead store with a pure value contributes no uses.
  Minimal builds preserve every store, so all their operands must stay live.
  They skip the first-write rule to protect reads of unwritten elements.
  If packing fails, retry with a kill when consecutive stores in one block
  overwrite every element of an array.
* Block tests count as uses at block end.

Backward dataflow starts from all blocks, including regions with no path to an exit.
Fast and standard builds require an exit. A switch without a default exits on a miss.
Both passes seed every block and converge monotonically.
"""

from libc.stdint cimport SIZE_MAX, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcmp, memcpy, memset
from libcpp.algorithm cimport sort
from libcpp.vector cimport vector

from sonolus.backend._opt.ir cimport (
    BlockInfo,
    EDGE_COND_NONE,
    Edge,
    FLAG_SIDE_EFFECT,
    FLAG_STMT_ROOT,
    Func,
    Instr,
    PLACE_DYNAMIC_BLOCK,
    PLACE_TEMP_ARRAY,
    PLACE_TEMP_SCALAR,
    PLACE_TEMP_SIZE0,
    PlaceInfo,
)
from sonolus.backend._opt._ops_gen cimport OPX_CONST, OPX_GET, OPX_SET

from sonolus.backend._opt.ir import marshal_in


# --------------------------------------------------------------------------
# Collect the temps read in a value or place subtree into the current live set.
# --------------------------------------------------------------------------

cdef void _gen_value(Instr* instrs, uint32_t* args, PlaceInfo* places,
                     LiveSet bs, int32_t vid) noexcept nogil:
    cdef uint16_t op = instrs[vid].op
    cdef int32_t astart, nargs, k, pid
    cdef uint8_t kind
    cdef int32_t br, iv
    if op == OPX_CONST:
        return
    if op == OPX_GET:
        pid = instrs[vid].aux
        kind = places[pid].kind
        br = places[pid].block_ref
        iv = places[pid].index_val
        if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
            live_add(bs, br)
        elif kind == PLACE_DYNAMIC_BLOCK:
            _gen_value(instrs, args, places, bs, br)
        if iv >= 0:
            _gen_value(instrs, args, places, bs, iv)
        return
    # Runtime op (pure or side-effecting): read every operand subtree.
    astart = instrs[vid].arg_start
    nargs = instrs[vid].nargs
    for k in range(nargs):
        _gen_value(instrs, args, places, bs, <int32_t>args[astart + k])


cdef void _gen_place_write(Instr* instrs, uint32_t* args, PlaceInfo* places,
                           LiveSet bs, int32_t pid) noexcept nogil:
    # Uses contributed by an OPX_SET *target* place: the block temp is a def
    # (not a use), but a dynamic block pointer and a dynamic index are reads.
    cdef uint8_t kind = places[pid].kind
    cdef int32_t br = places[pid].block_ref
    cdef int32_t iv = places[pid].index_val
    if kind == PLACE_DYNAMIC_BLOCK:
        _gen_value(instrs, args, places, bs, br)
    if iv >= 0:
        _gen_value(instrs, args, places, bs, iv)


# --------------------------------------------------------------------------
# Bitset helpers over multi-word blocks.
# --------------------------------------------------------------------------

cdef inline uint64_t* _c64(int64_t count) except NULL:
    # Check the full product before narrowing to the allocator's size_t.
    cdef int64_t n = count if count > 0 else 1
    if <uint64_t>n > SIZE_MAX // sizeof(uint64_t):
        raise MemoryError()
    cdef uint64_t* p = <uint64_t*>calloc(<size_t>n, sizeof(uint64_t))
    if p == NULL:
        raise MemoryError()
    return p


cdef inline void _or_into(uint64_t* dst, const uint64_t* src, int32_t nw) noexcept nogil:
    cdef int32_t w
    for w in range(nw):
        dst[w] |= src[w]


# --------------------------------------------------------------------------
# Liveness result object.
# --------------------------------------------------------------------------

cdef class BitRows:
    def __cinit__(self, int32_t height, int32_t n_words):
        if height < 0 or n_words < 0:
            raise ValueError("Negative bitset dimensions")
        self.stride = (<int64_t>n_words + 63) >> 6
        self.active.resize((<size_t>height + 63) >> 6)
        if self.stride and self.active.size() > SIZE_MAX // self.stride:
            raise MemoryError()
        self.pages.resize(self.active.size() * self.stride)


cdef class LiveSet:
    def __cinit__(self, int32_t nw):
        self.count = 0
        self.bits.resize(nw if nw else 1)
        self.active.resize(nw)
        self.index.resize(nw)


cdef inline int32_t _array_target(Func f, int32_t i) noexcept nogil:
    cdef Instr* ins = &f.instrs[i]
    if ins.op == OPX_SET and (ins.flags & FLAG_STMT_ROOT) and f.places[ins.aux].kind == PLACE_TEMP_ARRAY:
        return f.places[ins.aux].block_ref
    return -1


cdef class Liveness:
    def __cinit__(self):
        self.func = None
        self.array_defs_out = NULL

    def __dealloc__(self):
        free(self.array_defs_out)

    cdef void live_at_end(self, int32_t b, LiveSet live) noexcept nogil:
        cdef int32_t w, test = self.func.blocks[b].test_val
        cdef int32_t t
        cdef uint64_t word, arrays
        cdef uint64_t* defined = &self.array_defs_out[<int64_t>b * self.array_word_count]
        cdef size_t j
        clear_live(live)
        for j in range(self.live_out.active[b >> 6].size()):
            w = self.live_out.active[b >> 6][j]
            word = word_at(self.live_out, b, w)
            # Only a written array has a first-write boundary. Keep
            # never-written arrays live through entry in their own slots.
            arrays = word & self.array_written[w]
            while arrays:
                t = first_set_bit(w, arrays)
                if not bs_get(defined, self.array_index[t]):
                    word &= ~(<uint64_t>1 << (t & 63))
                arrays &= arrays - 1
            put_word(live, w, word)
        if test >= 0:
            _gen_value(self.func.instrs, self.func.args, self.func.places, live, test)

    cdef bint step_backward(self, int32_t i, LiveSet live) noexcept nogil:
        """Apply one statement root's transfer. Return whether a temp target was live after it."""
        cdef Instr* instrs = self.func.instrs
        cdef uint32_t* args = self.func.args
        cdef PlaceInfo* places = self.func.places
        cdef int32_t target, pid, vid
        cdef uint8_t kind
        cdef bint target_live = False
        if instrs[i].op != OPX_SET:
            _gen_value(instrs, args, places, live, i)
            return False

        pid = instrs[i].aux
        vid = <int32_t>args[instrs[i].arg_start]
        kind = places[pid].kind
        if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
            target = places[pid].block_ref
            target_live = bs_get(live.bits.data(), target)
            # Size-0 stores are never defs. Skip operands only if the store will be dropped.
            if kind != PLACE_TEMP_SIZE0:
                if not self.preserve_stores and not target_live and not (instrs[vid].flags & FLAG_SIDE_EFFECT):
                    return False
                if kind == PLACE_TEMP_SCALAR or self.array_kill[i]:
                    live_discard(live, target)
        _gen_place_write(instrs, args, places, live, pid)
        _gen_value(instrs, args, places, live, vid)
        return target_live

    cdef object _bitset_names(self, const uint64_t* bs):
        cdef Func f = self.func
        cdef set out = set()
        cdef int32_t t
        for t in range(self.n_temps):
            if bs_get(bs, t):
                out.add(f.names[f.temps[t].name_id])
        return out

    # --- python debug accessors -------------------------------------------

    def live_names(self):
        """Replay the converged transfers to recover block and statement liveness."""
        cdef dict live_in = {}, live_out = {}, stmt_live = {}
        cdef Func f = self.func
        cdef int32_t b, i, start, w
        cdef vector[uint64_t] row = vector[uint64_t](self.n_words)
        cdef LiveSet live = LiveSet(self.n_words)
        for b in range(self.n_blocks):
            for w in range(self.n_words):
                row[w] = word_at(self.live_out, b, w)
            live_out[b] = self._bitset_names(row.data())
            self.live_at_end(b, live)
            start = f.blocks[b].instr_start
            for i in range(start + f.blocks[b].instr_count - 1, start - 1, -1):
                if f.instrs[i].flags & FLAG_STMT_ROOT:
                    stmt_live[i] = self._bitset_names(live.bits.data())
                    self.step_backward(i, live)
            live_in[b] = self._bitset_names(live.bits.data())
        return live_in, live_out, dict(sorted(stmt_live.items()))

    def array_defs_out_names(self):
        cdef dict d = {}
        cdef int32_t b, t
        cdef Func f = self.func
        cdef uint64_t* row
        for b in range(self.n_blocks):
            row = &self.array_defs_out[<int64_t>b * self.array_word_count]
            d[b] = {f.names[f.temps[t].name_id] for t in range(f.n_temps)
                    if bs_get(self.array_written.data(), t) and bs_get(row, self.array_index[t])}
        return d

    def is_array_init_map(self):
        """Report which array stores end the previous value's lifetime in the current analysis."""
        cdef dict d = {}
        cdef Func f = self.func
        cdef int32_t i
        for i in range(self.n_instrs):
            if _array_target(f, i) >= 0:
                d[i] = bool(self.array_kill[i])
        return d


# --------------------------------------------------------------------------
# The analysis.
# --------------------------------------------------------------------------

cdef void check_exit(Func func) except *:
    # With no default edge the callback exits on a switch miss.
    cdef int32_t b, e, start
    for b in range(func.n_blocks):
        start = func.blocks[b].edge_start
        for e in range(start, start + func.blocks[b].edge_count):
            if func.edges[e].cond_kind == EDGE_COND_NONE:
                break
        else:
            return
    if func.n_blocks:
        raise ValueError("Never terminates, since no path reaches an exit; make sure every loop can be exited")


cdef void _index_predecessors(Func func, int32_t* head, int32_t* src) noexcept nogil:
    # Start with a zeroed head of length n_blocks + 1. Fill each row
    # backwards in edge order so its end becomes its start. The final
    # sentinel stays at n_edges, and parallel edges keep their order.
    cdef int32_t b, e
    for e in range(func.n_edges):
        head[func.edges[e].dst] += 1
    for b in range(func.n_blocks):
        head[b + 1] += head[b]
    for e in range(func.n_edges - 1, -1, -1):
        b = func.edges[e].dst
        head[b] -= 1
        src[head[b]] = func.edges[e].src


cdef void _reverse_postorder(Func f, int32_t* order) except *:
    # Out-of-SSA puts phi copy blocks at the end of the arena.
    cdef int32_t n = f.n_blocks
    cdef vector[int32_t] path = vector[int32_t](n)
    cdef vector[int32_t] edge = vector[int32_t](n, -1)
    cdef int32_t root, b, s, depth
    for root in range(f.n_blocks):
        if edge[root] >= 0:
            continue
        path[0] = root
        edge[root] = 0
        depth = 1
        while depth:
            b = path[depth - 1]
            if edge[b] == f.blocks[b].edge_count:
                depth -= 1
                n -= 1
                order[n] = b
                continue
            s = f.edges[f.blocks[b].edge_start + edge[b]].dst
            edge[b] += 1
            if edge[s] < 0:
                path[depth] = s
                edge[s] = 0
                depth += 1


cdef class _BlockWorklist:
    # Sweep in graph order to let both arms of a branch reach the join
    # before visiting it. Reverse direction on each sweep so a chain of
    # backedges can propagate changes in one pass too.
    cdef vector[int32_t] order, rank
    cdef vector[uint8_t] pending
    cdef int32_t pos, stop, step
    cdef int32_t low, high

    def __cinit__(self, Func func not None):
        cdef int32_t n = func.n_blocks
        self.order.resize(n)
        self.rank.resize(n)
        self.pending.resize(n)
        _reverse_postorder(func, self.order.data())
        cdef int32_t i
        for i in range(n):
            self.rank[self.order[i]] = i

    cdef void reset(self, bint forward) noexcept nogil:
        cdef int32_t n = <int32_t>self.order.size()
        if n:
            memset(self.pending.data(), 1, n)
        self.pos = 0 if forward else n - 1
        self.stop = n if forward else -1
        self.step = 1 if forward else -1
        self.low = n
        self.high = 0

    cdef void add(self, int32_t block) noexcept nogil:
        cdef int32_t i = self.rank[block]
        if self.pending[i]:
            return
        self.pending[i] = 1
        # Extend this sweep if the block lies ahead. Only changes
        # behind the cursor need another pass over part of the graph.
        if self.step > 0 and i >= self.pos:
            self.stop = max(self.stop, i + 1)
        elif self.step < 0 and i <= self.pos:
            self.stop = min(self.stop, i - 1)
        else:
            self.low = min(self.low, i)
            self.high = max(self.high, i + 1)

    cdef int32_t pop(self) noexcept nogil:
        cdef int32_t i
        while True:
            while self.pos != self.stop:
                i = self.pos
                self.pos += self.step
                if self.pending[i]:
                    self.pending[i] = 0
                    return self.order[i]
            if self.low >= self.high:
                return -1
            self.step = -self.step
            self.pos = self.low if self.step > 0 else self.high - 1
            self.stop = self.high if self.step > 0 else self.low - 1
            self.low = <int32_t>self.order.size()
            self.high = 0


cdef void _mark_array_writes(Liveness L, _BlockWorklist work, int32_t* pred_head, int32_t* pred_src) except *:
    cdef Func func = L.func
    cdef BlockInfo* blocks = func.blocks
    cdef Edge* edges = func.edges
    cdef int32_t i, b, t, e

    # Count only written arrays in the forward analysis. They can be
    # far apart in temp id order, separated by thousands of scalars.
    cdef int32_t na, n_arrays = 0
    L.array_written.resize(L.n_words)
    # Minimal builds keep every read, including reads of unwritten elements.
    # A first write to one element cannot kill the rest of the array.
    if not L.preserve_stores:
        for i in range(func.n_instrs):
            t = _array_target(func, i)
            if t < 0 or bs_get(L.array_written.data(), t):
                continue
            if n_arrays == 0:
                L.array_index.resize(func.n_temps)
            bs_set(L.array_written.data(), t)
            L.array_index[t] = n_arrays
            n_arrays += 1
    na = (<int64_t>n_arrays + 63) >> 6
    L.array_word_count = na
    L.array_defs_out = _c64(<int64_t>func.n_blocks * na)

    if not na:
        return

    cdef vector[uint64_t] acc = vector[uint64_t](na)
    cdef int32_t istart, icount
    cdef uint64_t* row

    with nogil:
        work.reset(True)
        while (b := work.pop()) >= 0:
            row = &L.array_defs_out[<int64_t>b * na]
            memset(acc.data(), 0, <size_t>na * sizeof(uint64_t))
            for e in range(pred_head[b], pred_head[b + 1]):
                _or_into(acc.data(), &L.array_defs_out[<int64_t>pred_src[e] * na], na)
            istart = blocks[b].instr_start
            icount = blocks[b].instr_count
            for i in range(istart, istart + icount):
                t = _array_target(func, i)
                if t >= 0:
                    t = L.array_index[t]
                    L.array_kill[i] = not bs_get(acc.data(), t)
                    bs_set(acc.data(), t)
            if memcmp(acc.data(), row, <size_t>na * sizeof(uint64_t)):
                memcpy(row, acc.data(), <size_t>na * sizeof(uint64_t))
                for e in range(blocks[b].edge_start, blocks[b].edge_start + blocks[b].edge_count):
                    work.add(edges[e].dst)


cdef Liveness compute_liveness(Func func, bint preserve_stores=False):
    # Minimal accepts exit-free CFGs even when bump allocation runs out of space.
    if not preserve_stores:
        check_exit(func)
    cdef Liveness L = Liveness()
    L.array_kill.resize(func.n_instrs)
    return _solve_liveness(func, L, preserve_stores)


cdef Liveness retry_minimal_liveness(Func func):
    # No other temp is assigned during a run of stores to the same array.
    # Each store still interferes with every temp live across it. Once
    # the run covers all slots, only a read in a store operand can carry
    # an old value through it. Kill at the last store so backward replay
    # still sees those reads, including reads in dynamic indices.
    cdef Liveness L = Liveness()
    cdef int32_t b, start, i, t, previous, offset
    cdef PlaceInfo* place
    cdef set written = set()
    for b in range(func.n_blocks):
        start = func.blocks[b].instr_start
        previous = -1
        for i in range(start, start + func.blocks[b].instr_count):
            if not (func.instrs[i].flags & FLAG_STMT_ROOT):
                continue
            t = _array_target(func, i)
            if t != previous:
                written.clear()
                previous = t
            if t < 0:
                continue
            place = &func.places[func.instrs[i].aux]
            offset = place.offset
            if place.index_val >= 0 or not (0 <= offset < func.temps[t].size):
                continue
            written.add(offset)
            if len(written) == func.temps[t].size:
                if L.array_kill.empty():
                    L.array_kill.resize(func.n_instrs)
                L.array_kill[i] = 1
                written.clear()
    if L.array_kill.empty():
        return None
    return _solve_liveness(func, L, True)


cdef Liveness _solve_liveness(Func func, Liveness L, bint preserve_stores):
    L.func = func
    L.preserve_stores = preserve_stores

    cdef int32_t n_temps = func.n_temps
    cdef int32_t nb = func.n_blocks
    cdef int32_t ni = func.n_instrs
    cdef int32_t ne = func.n_edges
    cdef int32_t nw = (<int64_t>n_temps + 63) >> 6
    L.n_temps = n_temps
    L.n_blocks = nb
    L.n_instrs = ni
    L.n_words = nw

    cdef Instr* instrs = func.instrs
    cdef BlockInfo* blocks = func.blocks
    cdef int32_t i, b, w, e, istart, icount, s, j
    cdef bint changed

    L.live_out = BitRows(nb, nw)
    L.target_live.resize(ni)

    cdef vector[int32_t] pred_head = vector[int32_t](<size_t>nb + 1)
    cdef vector[int32_t] pred_src = vector[int32_t](ne)
    cdef LiveSet live = LiveSet(nw)
    cdef _BlockWorklist work = _BlockWorklist(func)

    _index_predecessors(func, pred_head.data(), pred_src.data())
    _mark_array_writes(L, work, pred_head.data(), pred_src.data())
    with nogil:
        # Include loops with no exit as well as blocks that can reach one.
        work.reset(False)
        while (b := work.pop()) >= 0:
            L.live_at_end(b, live)
            istart = blocks[b].instr_start
            icount = blocks[b].instr_count
            for i in range(istart + icount - 1, istart - 1, -1):
                if instrs[i].flags & FLAG_STMT_ROOT:
                    L.target_live[i] = L.step_backward(i, live)

            for e in range(pred_head[b], pred_head[b + 1]):
                s = pred_src[e]
                changed = False
                for j in range(live.count):
                    w = live.active[j]
                    if add_word(L.live_out, s, w, live.bits[w]):
                        changed = True
                if changed:
                    work.add(s)

    return L


# --------------------------------------------------------------------------
# Python-visible debug entry.
# --------------------------------------------------------------------------

def liveness_debug(entry, mode=None, callback=None):
    """Marshal ``entry`` into an arena, compute liveness, return name-set dicts.

    Returns ``{"live_in", "live_out", "stmt_live", "array_defs_out",
    "is_array_init", "n_blocks"}`` where the block keys are arena block ids
    (reverse-postorder, matching ``traverse_cfg_reverse_postorder(entry)``) and
    values are sets of the original source temp names. ``stmt_live`` maps
    statement-root instr indices to their live-out sets; ``is_array_init`` maps
    OPX_SET instr indices to whether that write is the array's first.
    """
    cdef Func func = <Func>marshal_in(entry, mode, callback)
    func.verify()
    cdef Liveness L = compute_liveness(func)
    live_in, live_out, stmt_live = L.live_names()
    return {
        "live_in": live_in,
        "live_out": live_out,
        "stmt_live": stmt_live,
        "array_defs_out": L.array_defs_out_names(),
        "is_array_init": L.is_array_init_map(),
        "n_blocks": L.n_blocks,
    }


# --------------------------------------------------------------------------
# Dominators: Cooper-Harvey-Kennedy iterative idom + dom-tree preorder.
# --------------------------------------------------------------------------

cdef class Dominators:
    def __cinit__(self):
        self.n_blocks = 0
        self.idom = NULL
        self.tin = NULL
        self.tout = NULL
        self.pred_head = NULL
        self.pred_src = NULL
        self.child_head = NULL
        self.child_list = NULL

    def __dealloc__(self):
        free(self.idom)
        free(self.tin)
        free(self.tout)
        free(self.pred_head)
        free(self.pred_src)
        free(self.child_head)
        free(self.child_list)

    cdef bint dominates(self, int32_t a, int32_t b) noexcept nogil:
        # a dominates b iff a's subtree interval encloses b's (reflexive).
        return self.tin[a] <= self.tin[b] and self.tout[b] <= self.tout[a]

    # --- python debug accessors ------------------------------------------

    def idom_map(self):
        cdef dict d = {}
        cdef int32_t b
        for b in range(self.n_blocks):
            d[b] = self.idom[b]
        return d

    def children_map(self):
        cdef dict d = {}
        cdef int32_t b, k
        for b in range(self.n_blocks):
            d[b] = [self.child_list[k] for k in range(self.child_head[b], self.child_head[b + 1])]
        return d

    def dominates_q(self, int a, int b):
        if not (0 <= a < self.n_blocks and 0 <= b < self.n_blocks):
            raise IndexError("block id out of range")
        return bool(self.dominates(<int32_t>a, <int32_t>b))


cdef int32_t _dom_intersect(int32_t* idom, int32_t a, int32_t b) noexcept nogil:
    # CHK "intersect": walk the two fingers up (by id == RPO number) to the
    # nearest common dominator.
    while a != b:
        while a > b:
            a = idom[a]
        while b > a:
            b = idom[b]
    return a


cdef Dominators compute_dominators(Func func):
    cdef Dominators D = Dominators()
    cdef int32_t nb = func.n_blocks
    cdef int32_t ne = func.n_edges
    D.n_blocks = nb
    if nb == 0:
        return D
    if func.entry_block != 0:
        raise ValueError("expected entry block first in reverse postorder")

    cdef int32_t i, b, s, p, new_idom, cur

    D.idom = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
    D.tin = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
    D.tout = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
    D.pred_head = <int32_t*>calloc(<size_t>nb + 1, sizeof(int32_t))
    D.pred_src = <int32_t*>malloc(<size_t>(ne if ne > 0 else 1) * sizeof(int32_t))
    D.child_head = <int32_t*>calloc(<size_t>nb + 1, sizeof(int32_t))
    D.child_list = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
    if (D.idom == NULL or D.tin == NULL or D.tout == NULL or D.pred_head == NULL
            or D.pred_src == NULL or D.child_head == NULL or D.child_list == NULL):
        raise MemoryError()

    _index_predecessors(func, D.pred_head, D.pred_src)

    # CHK iterative idom over RPO (block id order). entry (0) dominates itself.
    cdef int32_t entry = func.entry_block
    for b in range(nb):
        D.idom[b] = -1
    D.idom[entry] = entry
    cdef bint changed = True
    while changed:
        changed = False
        for b in range(nb):
            if b == entry:
                continue
            new_idom = -1
            for i in range(D.pred_head[b], D.pred_head[b + 1]):
                p = D.pred_src[i]
                if D.idom[p] == -1:
                    continue
                if new_idom == -1:
                    new_idom = p
                else:
                    new_idom = _dom_intersect(D.idom, p, new_idom)
            # On the first sweep each non-entry block must have an
            # earlier predecessor. Otherwise idom links need not decrease
            # and _dom_intersect cannot compare block ids.
            if new_idom < 0:
                raise ValueError(f"block {b} has no earlier predecessor in reverse postorder")
            if D.idom[b] != new_idom:
                D.idom[b] = new_idom
                changed = True

    # Dom-tree child CSR (each non-entry block is a child of its idom).
    cdef vector[int32_t] cursor
    cursor.resize(nb)
    for b in range(nb):
        if b != entry:
            D.child_head[D.idom[b] + 1] += 1
    for b in range(nb):
        D.child_head[b + 1] += D.child_head[b]
    for b in range(nb):
        cursor[b] = D.child_head[b]
    for b in range(nb):
        if b != entry:
            p = D.idom[b]
            D.child_list[cursor[p]] = b
            cursor[p] += 1

    # Each dominator subtree spans [tin, tout) in preorder. Ascend via
    # idom, keeping only the next child index for each active block.
    for b in range(nb):
        D.tin[b] = -1
        D.tout[b] = -1
        cursor[b] = D.child_head[b]
    cur = entry
    D.tin[cur] = 0
    cdef int32_t timer = 1
    while True:
        if cursor[cur] < D.child_head[cur + 1]:
            s = D.child_list[cursor[cur]]
            cursor[cur] += 1
            cur = s
            D.tin[cur] = timer
            timer += 1
        else:
            D.tout[cur] = timer
            if cur == entry:
                break
            cur = D.idom[cur]
    return D


def _dominators_for_verify(Func func not None):
    return compute_dominators(func).dominates_q


def dominators_debug(entry, mode=None, callback=None):
    """Marshal ``entry``, compute dominators, return idom / children / a few queries.

    Returns ``{"idom", "children", "n_blocks", "dominates"}`` keyed by arena block
    id (reverse-postorder). ``dominates`` is the callable O(1) query object.
    """
    cdef Func func = <Func>marshal_in(entry, mode, callback)
    func.verify()
    cdef Dominators D = compute_dominators(func)
    return {
        "idom": D.idom_map(),
        "children": D.children_map(),
        "n_blocks": D.n_blocks,
        "dominates": D.dominates_q,
    }


# --------------------------------------------------------------------------
# Loop forest: natural loops from dominator back edges.
# --------------------------------------------------------------------------

cdef class LoopForest:
    cdef void collect_members(self, int32_t loop_id, vector[int32_t]& result) except *:
        # Only LICM and the debug API need the member list. Materialize
        # one at a time, in ascending block order.
        cdef int32_t w, bit
        cdef size_t j
        cdef uint64_t word
        result.clear()
        for j in range(self.body.active[loop_id >> 6].size()):
            w = self.body.active[loop_id >> 6][j]
            word = word_at(self.body, loop_id, w)
            if word:
                for bit in range(64):
                    if (word >> bit) & <uint64_t>1:
                        result.push_back((w << 6) + bit)

    cdef bint in_loop(self, int32_t loop_id, int32_t block) noexcept nogil:
        return has_bit(self.body, loop_id, block)

    cdef bint crosses_loop(self, int32_t def_block, int32_t use_block) noexcept nogil:
        # Sinking a def into use_block crosses a loop iff use_block is in some
        # loop that does not contain def_block. Because the loops containing a
        # block form a nested chain, this holds iff def_block is not in
        # use_block's innermost loop.
        cdef int32_t li = self.innermost[use_block]
        if li < 0:
            return False
        return not self.in_loop(li, def_block)

    # --- python debug accessors ------------------------------------------

    def depth_map(self):
        cdef dict d = {}
        cdef int32_t b, li
        for b in range(self.n_blocks):
            li = self.innermost[b]
            d[b] = self.loop_depth[li] if li >= 0 else 0
        return d

    def innermost_map(self):
        cdef dict d = {}
        cdef int32_t b
        for b in range(self.n_blocks):
            d[b] = self.innermost[b]
        return d

    def loops(self):
        # For each loop id: (header, parent, depth, sorted body block ids).
        cdef list out = []
        cdef vector[int32_t] members
        cdef int32_t li
        for li in range(self.n_loops):
            self.collect_members(li, members)
            out.append((self.header[li], self.parent[li], self.loop_depth[li], members))
        return out

    def crosses_loop_q(self, int def_block, int use_block):
        if not (0 <= def_block < self.n_blocks and 0 <= use_block < self.n_blocks):
            raise IndexError("block id out of range")
        return bool(self.crosses_loop(<int32_t>def_block, <int32_t>use_block))


cdef LoopForest compute_loops(Func func, Dominators D):
    cdef LoopForest F = LoopForest()
    cdef int32_t nb = func.n_blocks
    cdef int32_t nwb = (<int64_t>nb + 63) >> 6
    cdef int32_t b, h, li, p, u, parent
    cdef vector[int32_t] stack
    cdef size_t j
    F.n_blocks = nb
    F.innermost.resize(nb, -1)

    # A header has at least one incoming edge from a block it dominates.
    # Merge all latches of the same header, including self and parallel edges.
    for h in range(nb):
        for p in range(D.pred_head[h], D.pred_head[h + 1]):
            if D.dominates(h, D.pred_src[p]):
                F.header.push_back(h)
                break
    F.n_loops = <int32_t>F.header.size()
    F.body = BitRows(F.n_loops, nwb)
    F.parent.resize(F.n_loops)
    F.loop_depth.resize(F.n_loops)

    # Natural loops are disjoint or nested. An enclosing header dominates
    # the inner header and precedes it in RPO, so on reaching each header
    # its current innermost loop is its parent.
    for li in range(F.n_loops):
        h = F.header[li]
        parent = F.innermost[h]
        F.parent[li] = parent
        F.loop_depth[li] = F.loop_depth[parent] + 1 if parent >= 0 else 1

        # Start the backward walk at the header, following only latches
        # there and all predecessors elsewhere. Mark on push so we never
        # leave the loop via a second visit to the header.
        add_bit(F.body, li, h)
        stack.push_back(h)
        while not stack.empty():
            b = stack.back()
            stack.pop_back()
            F.innermost[b] = li
            for p in range(D.pred_head[b], D.pred_head[b + 1]):
                u = D.pred_src[p]
                if b == h and not D.dominates(h, u):
                    continue
                if add_bit(F.body, li, u):
                    stack.push_back(u)

    # LICM requires ascending block ids. A tile's list of columns is
    # shared by 64 rows, so order it once after all insertions.
    for j in range(F.body.active.size()):
        sort(F.body.active[j].begin(), F.body.active[j].end())
    return F


def loops_debug(entry, mode=None, callback=None):
    """Marshal ``entry``, compute dominators + loop forest, return a summary dict.

    Keyed by arena block id (reverse-postorder). ``crosses`` is the O(1)
    ``crosses_loop(def_block, use_block)`` query used by treeify.
    """
    cdef Func func = <Func>marshal_in(entry, mode, callback)
    func.verify()
    cdef Dominators D = compute_dominators(func)
    cdef LoopForest F = compute_loops(func, D)
    return {
        "depth": F.depth_map(),
        "innermost": F.innermost_map(),
        "loops": F.loops(),
        "n_blocks": F.n_blocks,
        "n_loops": F.n_loops,
        "crosses": F.crosses_loop_q,
    }
