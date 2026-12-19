# cython: language_level=3
"""Mid-end passes over the arena IR.

This module implements the mid-end of the optimizer, all operating on the
``Func`` arena produced by ``marshal_in``:

* ``cfg_cleanup`` -- structural CFG cleanup (const-test fold, edge dedup, empty
  forwarder threading, single-pred/succ chain merge, bounded pre-SSA
  tail-duplication, unreachable elimination, shared-exit canonicalization).
  Requires non-SSA input.
* ``build_ssa`` -- value-based SSA construction (Braun et al., on-the-fly with
  trivial-phi removal).
* the SSA passes ``sccp`` (sparse conditional constant propagation), ``gvn``
  (dominator-scoped value numbering), ``dce`` (data/control dependencies with
  conservative cycle termination), ``licm``, and ``rewrite_switch``,
  plus the ``midend_round`` (fast) / ``midend_standard`` (-O2) orchestrators that
  sequence them and repeat the core round on change.
* ``out_of_ssa`` -- naive correctness-first de-SSA (materialize values to temps,
  phis to parallel copies on split edges) used by the debug/inspection entry
  points; production lowering uses ``lower_from_ssa`` in ``lower.pyx``.

cfg_cleanup design
------------------
The input arena (fresh from ``marshal_in``) is a *forest*: marshal-in does no
value CSE, so every block's instruction slice is a set of independent statement
and test trees with no shared sub-values. That makes the pass structure-only:
it never rewrites instructions, it reorganizes the *block/edge graph* and records
which source blocks' statement trees feed each output block (a "chain").

A logical graph is built over the source block ids:

* ``alive``/``is_head`` -- a live output block is a "head"; a source block merged
  into another head (single-pred/succ chain merge) is killed.
* per head, a *chain* of source block ids (linked-list node pool): the output
  block's statements are the concatenation of the chain members' statements and
  its test/edges come from the chain *tail*.
* a flat array of logical edges ``(src_head, dst_head, cond)``; parallel edges
  between a head pair are legal (see the edge-shape contract in ir.pxd).

Transformations run to a fixpoint (each is monotone or bounded, so the pass
terminates and is deterministic -- everything iterates ids in order, no set
iteration):

* constant-test fold (pick the edge a constant test selects),
* parallel-edge dedup (dict-keyed-by-cond model),
* empty-block threading (forwarder elimination),
* single-pred/single-succ chain merge,
* bounded tail-duplication of <=1-statement blocks into single-uncond preds
  (pre-SSA only; guarded by ``phi_safe`` and a per-(head,target) firing cap that
  guarantees termination),
* unreachable elimination,
* shared-empty-exit canonicalization.

The cleaned logical graph is then rebuilt into a fresh ``Func`` arena by copying
each output block's statement/test trees out of the source arena (temps/consts
carried over 1:1, so identity is preserved), which keeps ``verify()`` green and
lets ``to_basic_blocks`` export it unchanged.
"""

from libc.stdint cimport int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy
from libc.math cimport floor, isfinite, isinf, isnan, signbit
from libcpp.algorithm cimport lower_bound
from libcpp.vector cimport vector

from sonolus.backend._opt.ir cimport (
    BlockInfo,
    Edge,
    EDGE_COND_NONE,
    EDGE_COND_VALUE,
    FLAG_CONST_IS_INT,
    FLAG_PINNED,
    FLAG_PURE,
    FLAG_SIDE_EFFECT,
    FLAG_STMT_ROOT,
    Func,
    Instr,
    PlaceInfo,
    PLACE_DYNAMIC_BLOCK,
    PLACE_REAL_BLOCK,
    PLACE_TEMP_ARRAY,
    PLACE_TEMP_SCALAR,
    PLACE_TEMP_SIZE0,
    PLACE_RUNTIME_CONST,
    PLACE_WRITABLE,
    TempInfo,
)
from sonolus.backend._opt._ops_gen cimport (
    OPX_CONST,
    OPX_GET,
    OPX_PHI,
    OPX_SET,
    OPX_UNDEF,
    OP_Add,
    OP_And,
    OP_Arccos,
    OP_Arcsin,
    OP_Cosh,
    OP_DecrementPostPointed,
    OP_DecrementPostShifted,
    OP_Divide,
    OP_Equal,
    OP_GetPointed,
    OP_GetShifted,
    OP_Greater,
    OP_GreaterOr,
    OP_If,
    OP_IncrementPostPointed,
    OP_IncrementPostShifted,
    OP_Less,
    OP_LessOr,
    OP_Log,
    OP_Max,
    OP_Min,
    OP_Mod,
    OP_Multiply,
    OP_Negate,
    OP_Not,
    OP_NotEqual,
    OP_Or,
    OP_Power,
    OP_Rem,
    OP_Remap,
    OP_RemapClamped,
    OP_RUNTIME_COUNT,
    OP_SetAddPointed,
    OP_SetAddShifted,
    OP_SetDividePointed,
    OP_SetDivideShifted,
    OP_SetModPointed,
    OP_SetModShifted,
    OP_SetMultiplyPointed,
    OP_SetMultiplyShifted,
    OP_SetPointed,
    OP_SetPowerPointed,
    OP_SetPowerShifted,
    OP_SetRemPointed,
    OP_SetRemShifted,
    OP_SetShifted,
    OP_SetSubtractPointed,
    OP_SetSubtractShifted,
    OP_Sinh,
    OP_Subtract,
    OP_Unlerp,
    OP_UnlerpClamped,
    SONOLUS_OP_FOLDABLE,
)
from sonolus.backend._opt.analysis cimport Dominators, LoopForest, compute_dominators, compute_loops
from sonolus.backend._opt.kernels cimport FOLD_OK, fold_op
from sonolus.backend._opt._khash cimport (
    khint_t,
    kh_destroy_i64i32,
    kh_get_i64i32,
    kh_i64i32_t,
    kh_init_i64i32,
    kh_put_i64i32,
)

from sonolus.backend._opt.ir import marshal_in, register_phase, to_basic_blocks


cdef inline bint _int32_block_const(double d) noexcept nogil:
    # A constant dynamic-block id folds to a static REAL_BLOCK int32 place only when
    # it is a finite integer in int32 range; the range check precedes the <int64_t>
    # cast so the cast is always in range (Cython lowers <int32_t>int(double) to a
    # raw C double->int cast, UB for inf/NaN/out-of-range). Duplicated from lower.pyx
    # (a cimport would create a midend<->lower cycle).
    return isfinite(d) and -2147483648.0 <= d <= 2147483647.0 and d == <double>(<int64_t>d)


cdef inline bint _bake_index_value(double folded_index, int32_t* off, int32_t* iv) noexcept nogil:
    # Bake a known-constant index into a place's offset, the way marshal-in bakes a literal one
    # (ir.pyx ``_intern_place``), and report whether it baked. Duplicated from lower.pyx, whose
    # copy carries the reasoning behind the double-typed bounds and behind leaving an
    # int32-overflowing sum unbaked where marshal-in refuses it outright.
    cdef int64_t baked_off
    if not _int32_block_const(folded_index):
        return False
    baked_off = <int64_t>off[0] + <int64_t>folded_index
    if not (-2147483648.0 <= <double>baked_off <= 2147483647.0):
        return False
    off[0] = <int32_t>baked_off
    iv[0] = -1
    return True


cdef inline bint _bake_const_index(Func src, int32_t* off, int32_t* iv) noexcept:
    if iv[0] < 0 or src.instrs[iv[0]].op != OPX_CONST:
        return False
    return _bake_index_value(src.consts[src.instrs[iv[0]].aux], off, iv)


cdef class _Cleaner:
    """Logical-graph CFG-cleanup working state over one source ``Func``."""

    cdef Func src
    cdef bint phi_safe
    cdef int32_t nb                 # source block count

    cdef uint8_t* alive             # [nb]  block still live
    cdef uint8_t* is_head           # [nb]  block is a chain head (an output block)
    cdef int32_t* nstmt             # [nb]  statement (FLAG_STMT_ROOT) count per source block

    # chain-node pool: node k -> (source block cn_src[k], next node cn_next[k]).
    cdef int32_t* cn_src
    cdef int32_t* cn_next
    cdef int32_t n_cn
    cdef int32_t cap_cn
    cdef int32_t* chain_head        # [nb]  first chain node of a head
    cdef int32_t* chain_tail        # [nb]  last chain node of a head

    # flat logical-edge arrays.
    cdef int32_t* e_src
    cdef int32_t* e_dst
    cdef uint8_t* e_ck              # EDGE_COND_NONE / EDGE_COND_VALUE
    cdef uint8_t* e_ci              # cond-is-int display bit
    cdef double* e_cond
    cdef uint8_t* e_alive
    cdef int32_t n_e
    cdef int32_t cap_e

    # Per-head edge adjacency (append-only intrusive lists into one node pool), so
    # every transform iterates a head's own edges instead of rescanning all n_e,
    # making one iteration O(nb + ne) rather than a naive O(nb * ne) rescan.
    # out_first/out_last bucket alive+stale edge ids by e_src; in_first/in_last by
    # e_dst. Entries are never removed: a kill (e_alive=0) or a redirect (e_src/e_dst
    # rewritten, with a fresh node appended to the new head's list) just leaves a
    # stale node behind, which consumers skip by re-checking e_alive and
    # e_src/e_dst == h. Appending at the tail keeps each head's live edges in
    # ascending edge-index order (merge/taildup only ever add edges to a
    # single-successor head, so a multi-edge switch head keeps its original order).
    cdef int32_t* adj_edge          # node -> edge id
    cdef int32_t* adj_next          # node -> next node (-1 = end of list)
    cdef int32_t n_adj
    cdef int32_t cap_adj
    cdef int32_t* out_first         # [nb]  first out-adjacency node of a head (by e_src)
    cdef int32_t* out_last          # [nb]
    cdef int32_t* in_first          # [nb]  first in-adjacency node of a head (by e_dst)
    cdef int32_t* in_last           # [nb]

    cdef int32_t entry_head
    # (head,target) pairs already tail-duped, keyed h*nb + c as a uint64 (nb*nb
    # overflows int32 at nb >= ~46341). A khash set rather than a dense nb*nb byte
    # matrix: the fired pairs are bounded by tail-dups actually performed, so the
    # dense form paid quadratic commit charge for a sparse membership set. Lookups
    # only, never iterated.
    cdef kh_i64i32_t* tailduped

    # Cached raw C pointers into the (read-only) source arena, so the nogil
    # transform passes never touch the ``self.src`` Python object attribute.
    cdef Instr* src_instrs
    cdef BlockInfo* src_blocks
    cdef double* src_consts

    # ---- construction ------------------------------------------------------

    def __cinit__(self, Func src, bint phi_safe):
        self.src = src
        self.src_instrs = src.instrs
        self.src_blocks = src.blocks
        self.src_consts = src.consts
        self.phi_safe = phi_safe
        self.nb = src.n_blocks
        self.alive = NULL
        self.is_head = NULL
        self.nstmt = NULL
        self.cn_src = NULL
        self.cn_next = NULL
        self.n_cn = 0
        self.cap_cn = 0
        self.chain_head = NULL
        self.chain_tail = NULL
        self.e_src = NULL
        self.e_dst = NULL
        self.e_ck = NULL
        self.e_ci = NULL
        self.e_cond = NULL
        self.e_alive = NULL
        self.n_e = 0
        self.cap_e = 0
        self.adj_edge = NULL
        self.adj_next = NULL
        self.n_adj = 0
        self.cap_adj = 0
        self.out_first = NULL
        self.out_last = NULL
        self.in_first = NULL
        self.in_last = NULL
        self.entry_head = src.entry_block
        self.tailduped = NULL
        self._build()

    def __dealloc__(self):
        free(self.alive)
        free(self.is_head)
        free(self.nstmt)
        free(self.cn_src)
        free(self.cn_next)
        free(self.chain_head)
        free(self.chain_tail)
        free(self.e_src)
        free(self.e_dst)
        free(self.e_ck)
        free(self.e_ci)
        free(self.e_cond)
        free(self.e_alive)
        free(self.adj_edge)
        free(self.adj_next)
        free(self.out_first)
        free(self.out_last)
        free(self.in_first)
        free(self.in_last)
        kh_destroy_i64i32(self.tailduped)  # NULL-safe

    cdef int32_t _ensure_edge_cap(self, int32_t need) except -1 nogil:
        # The edge arrays share cap_e and must grow together.
        if need <= self.cap_e:
            return 0
        cdef int32_t nc = self.cap_e if self.cap_e > 0 else 8
        cdef int32_t* p_i32
        cdef uint8_t* p_u8
        cdef double* p_dbl
        while nc < need:
            nc *= 2
        # realloc into a temporary and only publish the field on success, so a
        # failing realloc leaves the field pointing at the still-owned old buffer
        # (rather than the ``p = realloc(p, ...)`` anti-pattern that leaks it).
        p_i32 = <int32_t*>realloc(self.e_src, <size_t>nc * sizeof(int32_t))
        if p_i32 == NULL:
            with gil:
                raise MemoryError()
        self.e_src = p_i32
        p_i32 = <int32_t*>realloc(self.e_dst, <size_t>nc * sizeof(int32_t))
        if p_i32 == NULL:
            with gil:
                raise MemoryError()
        self.e_dst = p_i32
        p_u8 = <uint8_t*>realloc(self.e_ck, <size_t>nc * sizeof(uint8_t))
        if p_u8 == NULL:
            with gil:
                raise MemoryError()
        self.e_ck = p_u8
        p_u8 = <uint8_t*>realloc(self.e_ci, <size_t>nc * sizeof(uint8_t))
        if p_u8 == NULL:
            with gil:
                raise MemoryError()
        self.e_ci = p_u8
        p_dbl = <double*>realloc(self.e_cond, <size_t>nc * sizeof(double))
        if p_dbl == NULL:
            with gil:
                raise MemoryError()
        self.e_cond = p_dbl
        p_u8 = <uint8_t*>realloc(self.e_alive, <size_t>nc * sizeof(uint8_t))
        if p_u8 == NULL:
            with gil:
                raise MemoryError()
        self.e_alive = p_u8
        self.cap_e = nc
        return 0

    cdef int32_t _add_edge(self, int32_t s, int32_t d, uint8_t ck, uint8_t ci, double cond) except -1 nogil:
        cdef int32_t k = self.n_e
        self._ensure_edge_cap(k + 1)
        self.e_src[k] = s
        self.e_dst[k] = d
        self.e_ck[k] = ck
        self.e_ci[k] = ci
        self.e_cond[k] = cond
        self.e_alive[k] = 1
        self.n_e = k + 1
        self._push_out(s, k)
        self._push_in(d, k)
        return 0

    # ---- adjacency-list pool (append-only; see the field comment) --------------

    cdef int32_t _adj_alloc(self, int32_t edge) except -1 nogil:
        cdef int32_t k = self.n_adj
        cdef int32_t nc
        cdef int32_t* p
        if k + 1 > self.cap_adj:
            nc = self.cap_adj if self.cap_adj > 0 else 16
            while nc < k + 1:
                nc *= 2
            p = <int32_t*>realloc(self.adj_edge, <size_t>nc * sizeof(int32_t))
            if p == NULL:
                with gil:
                    raise MemoryError()
            self.adj_edge = p
            p = <int32_t*>realloc(self.adj_next, <size_t>nc * sizeof(int32_t))
            if p == NULL:
                with gil:
                    raise MemoryError()
            self.adj_next = p
            self.cap_adj = nc
        self.adj_edge[k] = edge
        self.adj_next[k] = -1
        self.n_adj = k + 1
        return k

    cdef int32_t _push_out(self, int32_t h, int32_t edge) except -1 nogil:
        cdef int32_t node = self._adj_alloc(edge)
        if self.out_first[h] == -1:
            self.out_first[h] = node
        else:
            self.adj_next[self.out_last[h]] = node
        self.out_last[h] = node
        return 0

    cdef int32_t _push_in(self, int32_t d, int32_t edge) except -1 nogil:
        cdef int32_t node = self._adj_alloc(edge)
        if self.in_first[d] == -1:
            self.in_first[d] = node
        else:
            self.adj_next[self.in_last[d]] = node
        self.in_last[d] = node
        return 0

    cdef int32_t _new_cn(self, int32_t src_block) except -1 nogil:
        cdef int32_t k = self.n_cn
        cdef int32_t nc
        cdef int32_t* p_i32
        if k + 1 > self.cap_cn:
            nc = self.cap_cn if self.cap_cn > 0 else 8
            while nc < k + 1:
                nc *= 2
            p_i32 = <int32_t*>realloc(self.cn_src, <size_t>nc * sizeof(int32_t))
            if p_i32 == NULL:
                with gil:
                    raise MemoryError()
            self.cn_src = p_i32
            p_i32 = <int32_t*>realloc(self.cn_next, <size_t>nc * sizeof(int32_t))
            if p_i32 == NULL:
                with gil:
                    raise MemoryError()
            self.cn_next = p_i32
            self.cap_cn = nc
        self.cn_src[k] = src_block
        self.cn_next[k] = -1
        self.n_cn = k + 1
        return k

    cdef void _build(self) except *:
        cdef Func src = self.src
        cdef int32_t nb = self.nb
        cdef int32_t b, i, node

        self.alive = <uint8_t*>calloc(nb, sizeof(uint8_t))
        self.is_head = <uint8_t*>calloc(nb, sizeof(uint8_t))
        self.nstmt = <int32_t*>calloc(nb, sizeof(int32_t))
        self.chain_head = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        self.chain_tail = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        self.out_first = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        self.out_last = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        self.in_first = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        self.in_last = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        # The tail-dup firing set is only read by _taildup, which is skipped
        # entirely when phi_safe -- so allocate it lazily and never pay for it on
        # the phi_safe path (e.g. lower_from_ssa).
        if not self.phi_safe:
            self.tailduped = kh_init_i64i32()
            if self.tailduped == NULL:
                raise MemoryError()
        if (self.alive == NULL or self.is_head == NULL or self.nstmt == NULL
                or self.chain_head == NULL or self.chain_tail == NULL
                or self.out_first == NULL or self.out_last == NULL
                or self.in_first == NULL or self.in_last == NULL):
            raise MemoryError()

        # statement counts + one-element chain + empty adjacency lists per block.
        for b in range(nb):
            self.nstmt[b] = 0
            for i in range(src.blocks[b].instr_start, src.blocks[b].instr_start + src.blocks[b].instr_count):
                if src.instrs[i].flags & FLAG_STMT_ROOT:
                    self.nstmt[b] += 1
            node = self._new_cn(b)
            self.chain_head[b] = node
            self.chain_tail[b] = node
            self.out_first[b] = -1
            self.out_last[b] = -1
            self.in_first[b] = -1
            self.in_last[b] = -1

        # reachability from entry over source edges.
        cdef int32_t* stack = <int32_t*>malloc(<size_t>nb * sizeof(int32_t))
        if stack == NULL:
            raise MemoryError()
        cdef int32_t sp = 0
        cdef int32_t cur, d
        self.alive[self.entry_head] = 1
        stack[sp] = self.entry_head
        sp += 1
        while sp > 0:
            sp -= 1
            cur = stack[sp]
            for i in range(src.blocks[cur].edge_start, src.blocks[cur].edge_start + src.blocks[cur].edge_count):
                d = src.edges[i].dst
                if not self.alive[d]:
                    self.alive[d] = 1
                    stack[sp] = d
                    sp += 1
        free(stack)

        for b in range(nb):
            self.is_head[b] = self.alive[b]

        # copy source edges between reachable blocks into the logical-edge array.
        for i in range(src.n_edges):
            b = src.edges[i].src
            d = src.edges[i].dst
            if self.alive[b] and self.alive[d]:
                self._add_edge(b, d, src.edges[i].cond_kind, src.edges[i].cond_is_int, src.edges[i].cond)

    # ---- chain helpers -----------------------------------------------------

    cdef int32_t _chain_nstmt(self, int32_t head) noexcept nogil:
        cdef int32_t total = 0
        cdef int32_t node = self.chain_head[head]
        while node != -1:
            total += self.nstmt[self.cn_src[node]]
            node = self.cn_next[node]
        return total

    cdef void _append_chain_transfer(self, int32_t a, int32_t b) noexcept nogil:
        # Splice b's chain onto a (b is about to be killed; reuse its nodes).
        self.cn_next[self.chain_tail[a]] = self.chain_head[b]
        self.chain_tail[a] = self.chain_tail[b]

    cdef int32_t _append_chain_copy(self, int32_t a, int32_t b) except -1 nogil:
        # Append a fresh copy of b's chain onto a (b stays live -- tail-dup).
        cdef int32_t node = self.chain_head[b]
        cdef int32_t nn
        while node != -1:
            nn = self._new_cn(self.cn_src[node])
            self.cn_next[self.chain_tail[a]] = nn
            self.chain_tail[a] = nn
            node = self.cn_next[node]
        return 0

    # ---- edge helpers ------------------------------------------------------

    cdef bint _has_value_edge(self, int32_t h) noexcept nogil:
        cdef int32_t node = self.out_first[h]
        cdef int32_t i
        while node != -1:
            i = self.adj_edge[node]
            if self.e_alive[i] and self.e_src[i] == h and self.e_ck[i] == EDGE_COND_VALUE:
                return True
            node = self.adj_next[node]
        return False

    cdef int32_t _single_none_succ(self, int32_t h, int32_t* edge_out) noexcept nogil:
        # If h has exactly one alive out-edge and it is unconditional, return the
        # target head and set *edge_out to the edge index; else return -1.
        cdef int32_t node = self.out_first[h]
        cdef int32_t i
        cdef int32_t cnt = 0
        cdef int32_t the = -1
        while node != -1:
            i = self.adj_edge[node]
            if self.e_alive[i] and self.e_src[i] == h:
                cnt += 1
                the = i
            node = self.adj_next[node]
        if cnt != 1 or self.e_ck[the] != EDGE_COND_NONE:
            return -1
        edge_out[0] = the
        return self.e_dst[the]

    # ---- transformations ---------------------------------------------------

    cdef bint _const_fold(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t h, i, tv, tail_block, live_edge, node
        cdef double tval
        for h in range(self.nb):
            if not self.alive[h] or not self.is_head[h]:
                continue
            if not self._has_value_edge(h):
                continue
            tail_block = self.cn_src[self.chain_tail[h]]
            tv = self.src_blocks[tail_block].test_val
            if tv < 0 or self.src_instrs[tv].op != OPX_CONST:
                continue
            tval = self.src_consts[self.src_instrs[tv].aux]
            # Edge selection: value edge whose cond == test, else the
            # unconditional (default) edge, else the block becomes an exit.
            live_edge = -1
            node = self.out_first[h]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == h and self.e_ck[i] == EDGE_COND_VALUE:
                    if self.e_cond[i] == tval:  # C ==: NaN matches nothing; -0.0 == 0.0
                        live_edge = i
                        break
                node = self.adj_next[node]
            if live_edge == -1:
                node = self.out_first[h]
                while node != -1:
                    i = self.adj_edge[node]
                    if self.e_alive[i] and self.e_src[i] == h and self.e_ck[i] == EDGE_COND_NONE:
                        live_edge = i
                        break
                    node = self.adj_next[node]
            node = self.out_first[h]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == h and i != live_edge:
                    self.e_alive[i] = 0
                    changed = True
                node = self.adj_next[node]
            if live_edge != -1 and self.e_ck[live_edge] != EDGE_COND_NONE:
                self.e_ck[live_edge] = EDGE_COND_NONE
                self.e_ci[live_edge] = 0
                self.e_cond[live_edge] = 0.0
                changed = True
        return changed

    cdef bint _dedup(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t h, i, j, default_dst, node_i, node_j
        for h in range(self.nb):
            if not self.alive[h] or not self.is_head[h]:
                continue
            # value edge to the same target as the default edge is redundant.
            default_dst = -1
            node_i = self.out_first[h]
            while node_i != -1:
                i = self.adj_edge[node_i]
                if self.e_alive[i] and self.e_src[i] == h and self.e_ck[i] == EDGE_COND_NONE:
                    default_dst = self.e_dst[i]
                    break
                node_i = self.adj_next[node_i]
            if default_dst != -1:
                node_i = self.out_first[h]
                while node_i != -1:
                    i = self.adj_edge[node_i]
                    if (self.e_alive[i] and self.e_src[i] == h
                            and self.e_ck[i] == EDGE_COND_VALUE and self.e_dst[i] == default_dst):
                        self.e_alive[i] = 0
                        changed = True
                    node_i = self.adj_next[node_i]
            # duplicate edges keyed by cond (the outgoing dict collapses these). The
            # inner cursor starts after node_i, so j ranges over strictly-later edges
            # (out[h] stays in ascending edge-index order for a multi-edge head).
            node_i = self.out_first[h]
            while node_i != -1:
                i = self.adj_edge[node_i]
                if self.e_alive[i] and self.e_src[i] == h:
                    node_j = self.adj_next[node_i]
                    while node_j != -1:
                        j = self.adj_edge[node_j]
                        if (self.e_alive[j] and self.e_src[j] == h
                                and self.e_ck[i] == self.e_ck[j]
                                and (self.e_ck[i] == EDGE_COND_NONE or self.e_cond[i] == self.e_cond[j])):
                            self.e_alive[j] = 0
                            changed = True
                        node_j = self.adj_next[node_j]
                node_i = self.adj_next[node_i]
        return changed

    cdef bint _thread_forwarders(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t h, i, the_edge, c, node
        for h in range(self.nb):
            if not self.alive[h] or not self.is_head[h]:
                continue
            if self._chain_nstmt(h) != 0:
                continue
            c = self._single_none_succ(h, &the_edge)
            if c == -1 or c == h:
                continue
            # h is a pure forwarder: redirect its predecessors straight to c.
            node = self.in_first[h]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_dst[i] == h:
                    self.e_dst[i] = c
                    self._push_in(c, i)
                node = self.adj_next[node]
            if h == self.entry_head:
                self.entry_head = c
            self.e_alive[the_edge] = 0
            self.alive[h] = 0
            self.is_head[h] = 0
            changed = True
        return changed

    cdef bint _merge_single(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t h, i, the_edge, c, incnt, node
        for h in range(self.nb):
            if not self.alive[h] or not self.is_head[h]:
                continue
            c = self._single_none_succ(h, &the_edge)
            if c == -1 or c == h or c == self.entry_head:
                continue
            incnt = 0
            node = self.in_first[c]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_dst[i] == c:
                    incnt += 1
                node = self.adj_next[node]
            if incnt != 1:
                continue
            # c has h as its only predecessor: absorb c into h.
            self.e_alive[the_edge] = 0
            self._append_chain_transfer(h, c)
            node = self.out_first[c]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == c:
                    self.e_src[i] = h
                    self._push_out(h, i)
                node = self.adj_next[node]
            self.alive[c] = 0
            self.is_head[c] = 0
            changed = True
        return changed

    cdef bint _taildup(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t h, i, the_edge, c, node
        cdef uint64_t pair_key
        cdef int put_ret
        if self.phi_safe:
            return False
        for h in range(self.nb):
            if not self.alive[h] or not self.is_head[h]:
                continue
            c = self._single_none_succ(h, &the_edge)
            if c == -1 or c == h or c == self.entry_head:
                continue
            if self._chain_nstmt(c) > 1:
                continue
            pair_key = <uint64_t>h * <uint64_t>self.nb + <uint64_t>c
            if kh_get_i64i32(self.tailduped, pair_key) != self.tailduped.n_buckets:
                continue
            # duplicate the tiny block c into h (h unconditionally reaches c), then
            # branch like c -- exposing threading. Bounded once per (h, c) pair. The
            # copied edges are appended with e_src == h, so they land in out[h], not
            # out[c]; iterating out[c] therefore never revisits them (no n_e snapshot
            # needed).
            kh_put_i64i32(self.tailduped, pair_key, &put_ret)
            if put_ret < 0:
                with gil:
                    raise MemoryError()
            self.e_alive[the_edge] = 0
            self._append_chain_copy(h, c)
            node = self.out_first[c]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == c:
                    self._add_edge(h, self.e_dst[i], self.e_ck[i], self.e_ci[i], self.e_cond[i])
                node = self.adj_next[node]
            changed = True
        return changed

    cdef bint _prune_unreachable(self) except -1 nogil:
        cdef bint changed = False
        cdef int32_t i, cur, d, sp, node
        cdef uint8_t* visited = <uint8_t*>calloc(self.nb, sizeof(uint8_t))
        cdef int32_t* stack = <int32_t*>malloc(<size_t>self.nb * sizeof(int32_t))
        if visited == NULL or stack == NULL:
            free(visited)
            free(stack)
            with gil:
                raise MemoryError()
        sp = 0
        visited[self.entry_head] = 1
        stack[sp] = self.entry_head
        sp += 1
        while sp > 0:
            sp -= 1
            cur = stack[sp]
            node = self.out_first[cur]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == cur:
                    d = self.e_dst[i]
                    if not visited[d]:
                        visited[d] = 1
                        stack[sp] = d
                        sp += 1
                node = self.adj_next[node]
        for i in range(self.nb):
            if self.alive[i] and self.is_head[i] and not visited[i]:
                self.alive[i] = 0
                self.is_head[i] = 0
                changed = True
        for i in range(self.n_e):
            if self.e_alive[i] and (not visited[self.e_src[i]] or not visited[self.e_dst[i]]):
                self.e_alive[i] = 0
                changed = True
        free(visited)
        free(stack)
        return changed

    cdef bint _canonicalize_exits(self) except -1:
        # Merge all statement-less no-outgoing (empty exit) blocks into one shared
        # exit; blocks with statements ending in exit keep their statements.
        cdef bint changed = False
        cdef list order = self._rpo_order()
        cdef int32_t first_exit = -1
        cdef int32_t h, i, node
        cdef bint has_out
        for h in order:
            if not self.alive[h] or not self.is_head[h]:
                continue
            has_out = False
            node = self.out_first[h]
            while node != -1:
                i = self.adj_edge[node]
                if self.e_alive[i] and self.e_src[i] == h:
                    has_out = True
                    break
                node = self.adj_next[node]
            if has_out or self._chain_nstmt(h) != 0:
                continue
            if first_exit == -1:
                first_exit = h
            else:
                node = self.in_first[h]
                while node != -1:
                    i = self.adj_edge[node]
                    if self.e_alive[i] and self.e_dst[i] == h:
                        self.e_dst[i] = first_exit
                        self._push_in(first_exit, i)
                    node = self.adj_next[node]
                self.alive[h] = 0
                self.is_head[h] = 0
                changed = True
        return changed

    # ---- ordering ----------------------------------------------------------

    cdef list _sorted_succ(self, int32_t h):
        # dst heads of h's alive edges, sorted (unconditional last, then by cond).
        cdef list items = []
        cdef int32_t node = self.out_first[h]
        cdef int32_t i
        while node != -1:
            i = self.adj_edge[node]
            if self.e_alive[i] and self.e_src[i] == h:
                if self.e_ck[i] == EDGE_COND_NONE:
                    items.append((1, 0.0, self.e_dst[i]))
                else:
                    items.append((0, self.e_cond[i], self.e_dst[i]))
            node = self.adj_next[node]
        items.sort()
        return [it[2] for it in items]

    cdef list _rpo_order(self):
        # Iterative postorder DFS (explicit stack) so a deep chain of blocks can
        # never overflow the C call stack. Postorder: successors visited in
        # _sorted_succ order, node appended after all its successors.
        cdef uint8_t* visited = <uint8_t*>calloc(self.nb, sizeof(uint8_t))
        if visited == NULL:
            raise MemoryError()
        cdef list post = []
        cdef list node_stack = [self.entry_head]
        cdef list succ_stack = [self._sorted_succ(self.entry_head)]
        cdef list idx_stack = [0]
        cdef int32_t depth, node, idx, d
        cdef list slist
        try:
            visited[self.entry_head] = 1
            while node_stack:
                depth = len(node_stack) - 1
                node = <int32_t>node_stack[depth]
                slist = <list>succ_stack[depth]
                idx = <int32_t>idx_stack[depth]
                if idx < len(slist):
                    idx_stack[depth] = idx + 1
                    d = <int32_t>slist[idx]
                    if not visited[d]:
                        visited[d] = 1
                        node_stack.append(d)
                        succ_stack.append(self._sorted_succ(d))
                        idx_stack.append(0)
                else:
                    post.append(node)
                    node_stack.pop()
                    succ_stack.pop()
                    idx_stack.pop()
        finally:
            free(visited)
        post.reverse()
        return post

    # ---- driver ------------------------------------------------------------

    cdef void run(self) except *:
        # Fixpoint of the CFG-cleanup transforms. Each transform iterates a head's
        # own edges through the per-head adjacency lists (see the field comment), so
        # one iteration is O(nb + ne) rather than a naive O(nb * ne) full-edge-array
        # rescan.
        # The six edge/chain transforms run in a ``nogil`` region (they touch only
        # the flat C arrays and the cached read-only source pointers; nogil is kept
        # to document their GIL-independence). ``_canonicalize_exits`` (RPO over
        # Python lists) stays under the GIL to keep the byte-exact exit-block
        # ordering; the GIL is toggled once per fixpoint iteration.
        cdef bint changed = True
        # 64-bit iteration cap: nb*nb overflows a 32-bit C ``long`` (Windows LLP64)
        # at nb >= ~46341, which would wrap negative and spuriously trip the
        # convergence guard on very large CFGs.
        cdef int64_t iters = 0
        cdef int64_t cap = <int64_t>self.nb * self.nb + self.n_e + 100000
        while changed:
            changed = False
            with nogil:
                if self._const_fold():
                    changed = True
                if self._dedup():
                    changed = True
                if self._thread_forwarders():
                    changed = True
                if self._merge_single():
                    changed = True
                if self._taildup():
                    changed = True
                if self._prune_unreachable():
                    changed = True
            if self._canonicalize_exits():
                changed = True
            iters += 1
            if iters > cap:
                raise RuntimeError("cfg_cleanup did not converge")

    # ---- rebuild -----------------------------------------------------------

    cdef int32_t _copy_place(self, Func dst, int32_t pid, int32_t k) except -1:
        cdef PlaceInfo* p = &self.src.places[pid]
        cdef int32_t new_block_ref = p.block_ref
        cdef int32_t new_index_val = -1
        if p.kind == PLACE_DYNAMIC_BLOCK:
            new_block_ref = self._copy_value(dst, p.block_ref, k)
        if p.index_val >= 0:
            new_index_val = self._copy_value(dst, p.index_val, k)
        return _add_place(dst, p.kind, p.flags, new_block_ref, new_index_val, p.offset)

    cdef int32_t _copy_value(self, Func dst, int32_t vid, int32_t k) except -1:
        cdef Instr* ins = &self.src.instrs[vid]
        cdef uint16_t op = ins.op
        cdef uint8_t flags = ins.flags
        cdef int32_t pid, j
        cdef list new_args
        if op == OPX_CONST:
            return dst._emit(OPX_CONST, flags, k, ins.aux, [])
        if op == OPX_GET:
            pid = self._copy_place(dst, ins.aux, k)
            return dst._emit(OPX_GET, flags, k, pid, [])
        if op == OPX_SET:
            raise AssertionError("OPX_SET in value position")
        new_args = [self._copy_value(dst, <int32_t>self.src.args[ins.arg_start + j], k)
                    for j in range(ins.nargs)]
        return dst._emit(op, flags, k, -1, new_args)

    cdef void _copy_stmt(self, Func dst, int32_t i, int32_t k) except *:
        cdef Instr* ins = &self.src.instrs[i]
        cdef int32_t val, pid
        if ins.op == OPX_SET:
            if self.src.places[ins.aux].kind == PLACE_DYNAMIC_BLOCK or self.src.places[ins.aux].index_val >= 0:
                pid = self._copy_place(dst, ins.aux, k)
                val = self._copy_value(dst, <int32_t>self.src.args[ins.arg_start], k)
            else:
                val = self._copy_value(dst, <int32_t>self.src.args[ins.arg_start], k)
                pid = self._copy_place(dst, ins.aux, k)
            dst._emit(OPX_SET, ins.flags, k, pid, [val])
        else:
            self._copy_value(dst, i, k)

    cdef Func rebuild(self):
        cdef Func src = self.src
        cdef Func dst = Func()
        cdef list order = self._rpo_order()
        cdef int32_t nb_out = len(order)
        cdef int32_t k, h, node, sb, i, tail_block
        cdef object pycond

        # blocks array.
        dst.blocks = <BlockInfo*>malloc(<size_t>nb_out * sizeof(BlockInfo))
        if dst.blocks == NULL:
            raise MemoryError()
        dst.n_blocks = nb_out
        dst.cap_blocks = nb_out
        dst.entry_block = 0

        # consts and temps carry over 1:1 so const/temp ids stay valid on copy.
        if src.n_consts > 0:
            dst.consts = <double*>malloc(<size_t>src.n_consts * sizeof(double))
            if dst.consts == NULL:
                raise MemoryError()
            memcpy(dst.consts, src.consts, <size_t>src.n_consts * sizeof(double))
        dst.n_consts = src.n_consts
        dst.cap_consts = src.n_consts
        dst._rebuild_const_intern()

        if src.n_temps > 0:
            dst.temps = <TempInfo*>malloc(<size_t>src.n_temps * sizeof(TempInfo))
            if dst.temps == NULL:
                raise MemoryError()
            memcpy(dst.temps, src.temps, <size_t>src.n_temps * sizeof(TempInfo))
        dst.n_temps = src.n_temps
        dst.cap_temps = src.n_temps
        dst.names = list(src.names)
        dst._temp_intern = dict(src._temp_intern)

        # boundary metadata needed by the exporter (enum block reproduction).
        dst._block_enum_by_id = dict(src._block_enum_by_id)
        dst.blocks_type = src.blocks_type
        dst.callback = src.callback
        dst._block_map = dict(src._block_map)

        cdef int32_t* head2idx = <int32_t*>malloc(<size_t>self.nb * sizeof(int32_t))
        if head2idx == NULL:
            raise MemoryError()
        for i in range(self.nb):
            head2idx[i] = -1
        for k in range(nb_out):
            head2idx[<int32_t>order[k]] = k

        for k in range(nb_out):
            h = <int32_t>order[k]
            dst.blocks[k].instr_start = dst.n_instrs
            dst.blocks[k].phi_start = 0
            dst.blocks[k].phi_count = 0
            dst.blocks[k].rpo = k
            dst.blocks[k].idom = -1
            # statements: all chain members, in order.
            node = self.chain_head[h]
            while node != -1:
                sb = self.cn_src[node]
                for i in range(src.blocks[sb].instr_start, src.blocks[sb].instr_start + src.blocks[sb].instr_count):
                    if src.instrs[i].flags & FLAG_STMT_ROOT:
                        self._copy_stmt(dst, i, k)
                node = self.cn_next[node]
            # test: only where actually used (block has a case edge).
            if self._has_value_edge(h):
                tail_block = self.cn_src[self.chain_tail[h]]
                if src.blocks[tail_block].test_val >= 0:
                    dst.blocks[k].test_val = self._copy_value(dst, src.blocks[tail_block].test_val, k)
                else:
                    dst.blocks[k].test_val = -1
            else:
                dst.blocks[k].test_val = -1
            dst.blocks[k].instr_count = dst.n_instrs - dst.blocks[k].instr_start
            # edges, sorted deterministically (unconditional last, then by cond).
            dst.blocks[k].edge_start = dst.n_edges
            for edge_idx in self._sorted_edge_indices(h):
                i = <int32_t>edge_idx
                if self.e_ck[i] == EDGE_COND_NONE:
                    pycond = None
                elif self.e_ci[i]:
                    pycond = int(self.e_cond[i])
                else:
                    pycond = float(self.e_cond[i])
                dst._push_edge(k, head2idx[self.e_dst[i]], pycond)
            dst.blocks[k].edge_count = dst.n_edges - dst.blocks[k].edge_start

        free(head2idx)
        return dst

    cdef list _sorted_edge_indices(self, int32_t h):
        cdef list items = []
        cdef int32_t node = self.out_first[h]
        cdef int32_t i
        while node != -1:
            i = self.adj_edge[node]
            if self.e_alive[i] and self.e_src[i] == h:
                if self.e_ck[i] == EDGE_COND_NONE:
                    items.append((1, 0.0, i))
                else:
                    items.append((0, self.e_cond[i], i))
            node = self.adj_next[node]
        items.sort()
        return [it[2] for it in items]


cdef Func cfg_cleanup(Func func, bint phi_safe):
    """Run CFG cleanup over ``func``; returns a fresh cleaned arena ``Func``.

    ``func`` must be in non-SSA form (no ``OPX_PHI``). cfg_cleanup is NOT
    phi-aware: its tree copier has no phi case and would recurse forever through
    a loop-carried phi's back-edge operand cycle, and its rebuild drops phis.
    ``phi_safe`` only disables the pre-SSA tail-duplication transform (used by the
    post-phi-elimination ``lower_from_ssa`` layout pass); it is not an SSA mode.
    """
    if func.is_ssa:
        raise ValueError(
            "cfg_cleanup requires non-SSA input; it is not phi-aware "
            "(phi_safe only disables tail-duplication, not phi handling)")
    cdef _Cleaner cleaner = _Cleaner(func, phi_safe)
    cleaner.run()
    return cleaner.rebuild()


def cleanup_func(entry, mode=None, callback=None, phi_safe=False):
    """marshal_in -> cfg_cleanup -> cleaned arena ``Func`` (verify()-able)."""
    cdef Func func = marshal_in(entry, mode, callback)
    return cfg_cleanup(func, phi_safe)


def run_cfg_cleanup(entry, mode=None, callback=None, phi_safe=False):
    """marshal_in -> cfg_cleanup -> to_basic_blocks (test/debug entry point)."""
    return to_basic_blocks(cleanup_func(entry, mode, callback, phi_safe))


# ==========================================================================
# SSA construction -- Braun et al. (CC'13) on-the-fly + trivial-phi removal.
#
# Only size-1 scalar temps promote: their OPX_GET/OPX_SET dissolve into value
# edges (readVariable / writeVariable). Arrays, size-0, real-block, and
# dynamic-block accesses stay as pinned OPX_GET/OPX_SET memory ops. A read of a
# never-written scalar yields the shared OPX_UNDEF value (a REACHABLE case, e.g.
# a provably-dead VarArray[Num,1] access). Phis are OPX_PHI instructions with one
# operand PER INCOMING EDGE, in the incoming-edge contract order (see ir.pxd).
#
# Construction runs over Python-level working state (GIL held; correctness-first)
# then compacts into a fresh tight arena ``Func`` with contiguous per-block instr
# slices (phis first) so the downstream nogil passes get the flat value-based form.
# ==========================================================================


cdef inline int32_t _mapped_ssa_index(list mapping, int32_t old) except -1:
    """Look up a compacted loose SSA value id, retaining dict-like failure checks."""
    cdef int32_t new
    if old < 0 or old >= len(mapping):
        raise KeyError(old)
    new = <int32_t>mapping[old]
    if new < 0:
        raise KeyError(old)
    return new


cdef inline uint64_t _ssa_def_key(int32_t temp, int32_t block) noexcept nogil:
    """Pack a temp/block pair injectively for the SSA current-definition map."""
    return (<uint64_t><uint32_t>temp << 32) | <uint64_t><uint32_t>block


cdef inline int32_t _last_write_before(vector[int32_t]& writes, int32_t block) except -1:
    # Deferred phi operands may be read well after this predecessor was filled.
    cdef size_t i
    if writes.empty():
        return 0
    if writes.back() < block:
        return writes.back()
    i = lower_bound(writes.begin(), writes.end(), block) - writes.begin()
    return writes[i - 1] if i > 0 else 0


cdef struct _LooseSSAValue:
    uint16_t op
    uint8_t flags
    uint8_t dead
    int32_t block
    int32_t aux
    int32_t arg_start
    int32_t nargs


cdef class _SSABuilder:
    cdef Func src
    cdef int32_t nb
    cdef int32_t entry
    cdef Dominators dom
    cdef vector[int32_t] read_limit          # latest backward-edge target up to each block
    cdef vector[vector[int32_t]] writes      # actual scalar definitions in RPO, excluding cached reads
    cdef vector[vector[int32_t]] seal_after  # blocks whose final predecessor is this block
    # loose value store (index == loose value-id)
    cdef vector[_LooseSSAValue] vals
    cdef vector[int32_t] operands
    cdef set undef_widened  # values used out of dominance region via phi(UNDEF,v)=v
    cdef dict phi_users     # phi -> users to revisit if it collapses
    cdef kh_i64i32_t* cur_def  # packed (temp, block) -> value; never iterated
    cdef vector[uint8_t] sealed
    cdef list block_phis    # per block: list of phi values (creation order)
    cdef list block_values  # per block: list of non-phi values (creation order)
    cdef list block_test    # per block: value or -1
    cdef int32_t undef_val
    # loose SSA place table
    cdef list sp_kind
    cdef list sp_flags
    cdef list sp_block_ref
    cdef list sp_index_val
    cdef list sp_offset
    cdef dict sp_intern

    def __cinit__(self, Func src):
        self.cur_def = NULL
        self.src = src
        self.nb = src.n_blocks
        self.entry = src.entry_block
        self.undef_widened = set()
        self.phi_users = {}
        self.cur_def = kh_init_i64i32()
        if self.cur_def == NULL:
            raise MemoryError()
        self.sealed.resize(self.nb)
        self.seal_after.resize(self.nb)
        self.read_limit.resize(self.nb)
        self.writes.resize(src.n_temps)
        self.block_phis = [[] for _ in range(self.nb)]
        self.block_values = [[] for _ in range(self.nb)]
        self.block_test = [-1] * self.nb
        self.undef_val = -1
        self.sp_kind = []
        self.sp_flags = []
        self.sp_block_ref = []
        self.sp_index_val = []
        self.sp_offset = []
        self.sp_intern = {}
        # Predecessors are in edge order, hence sorted by source RPO.
        # Seal after the last predecessor fills, visiting tied successors
        # by block id. Parallel edges share a seal but keep distinct phi slots.
        self.dom = compute_dominators(src)
        cdef int32_t b, first, last, end, target = self.entry
        cdef bint ordered = True
        for b in range(self.nb):
            first = self.dom.pred_head[b]
            end = self.dom.pred_head[b + 1]
            if first == end:
                self.sealed[b] = 1
            else:
                last = self.dom.pred_src[end - 1]
                self.seal_after[last].push_back(b)
                if last >= b:
                    target = b
            # Debug pipelines can append split blocks out of RPO. Shortcut
            # only while every block has an increasing path from entry,
            # so a dominator cannot have a higher id than its descendants.
            if b != self.entry and (first == end or self.dom.pred_src[first] >= b):
                ordered = False
            self.read_limit[b] = target if ordered else b

    def __dealloc__(self):
        kh_destroy_i64i32(self.cur_def)  # NULL-safe

    # -- loose value / place construction ---------------------------------

    cdef int32_t _append_descriptor(
        self,
        int32_t op,
        int32_t flags,
        int32_t block,
        int32_t aux,
        int32_t arg_start,
        int32_t nargs,
        bint register_in_block,
    ):
        cdef _LooseSSAValue value
        cdef int32_t vid
        cdef list block_order
        if self.vals.size() >= 2147483647:
            raise OverflowError("loose SSA value count exceeds the int32 arena limit")
        vid = <int32_t>self.vals.size()
        value.op = <uint16_t>op
        value.flags = <uint8_t>flags
        value.dead = 0
        value.block = block
        value.aux = aux
        value.arg_start = arg_start
        value.nargs = nargs
        if register_in_block:
            block_order = <list>(self.block_phis[block] if op == OPX_PHI else self.block_values[block])
        self.vals.push_back(value)
        if register_in_block:
            try:
                block_order.append(vid)
            except:
                self.vals.pop_back()
                raise
        return vid

    cdef int32_t _new_val0(self, int32_t op, int32_t flags, int32_t block, int32_t aux):
        if self.operands.size() > 2147483647:
            raise OverflowError("loose SSA operand count exceeds the int32 arena limit")
        return self._append_descriptor(op, flags, block, aux, <int32_t>self.operands.size(), 0, True)

    cdef int32_t _new_val1(self, int32_t op, int32_t flags, int32_t block, int32_t aux, int32_t arg):
        cdef size_t old_size = self.operands.size()
        cdef int32_t vid
        if old_size >= 2147483647:
            raise OverflowError("loose SSA operand count exceeds the int32 arena limit")
        self.operands.push_back(arg)
        try:
            vid = self._append_descriptor(op, flags, block, aux, <int32_t>old_size, 1, True)
        except:
            self.operands.resize(old_size)
            raise
        return vid

    cdef int32_t _new_valv(
        self, int32_t op, int32_t flags, int32_t block, int32_t aux, vector[int32_t]& args
    ):
        cdef size_t old_size = self.operands.size()
        cdef size_t count = args.size()
        cdef size_t k
        cdef int32_t vid
        if old_size > 2147483647 or count > 2147483647 - old_size:
            raise OverflowError("loose SSA operand count exceeds the int32 arena limit")
        try:
            for k in range(count):
                self.operands.push_back(args[k])
        except:
            self.operands.resize(old_size)
            raise
        try:
            vid = self._append_descriptor(op, flags, block, aux, <int32_t>old_size, <int32_t>count, True)
        except:
            self.operands.resize(old_size)
            raise
        return vid

    cdef void _set_phi_args(self, int32_t phi, list args) except *:
        cdef size_t old_size = self.operands.size()
        cdef size_t count = len(args)
        cdef object arg
        if self.vals[phi].arg_start != -1:
            raise AssertionError("phi operands already filled")
        if old_size > 2147483647 or count > 2147483647 - old_size:
            raise OverflowError("loose SSA operand count exceeds the int32 arena limit")
        try:
            for arg in args:
                self.operands.push_back(<int32_t>arg)
        except:
            self.operands.resize(old_size)
            raise
        self.vals[phi].arg_start = <int32_t>old_size
        self.vals[phi].nargs = <int32_t>count

    cdef int32_t _get_undef(self):
        if self.undef_val < 0:
            # UNDEF participates in the dense value-id space but is deliberately
            # absent from block_values; _compact places it explicitly.
            if self.operands.size() > 2147483647:
                raise OverflowError("loose SSA operand count exceeds the int32 arena limit")
            self.undef_val = self._append_descriptor(
                OPX_UNDEF, 0, self.entry, -1, <int32_t>self.operands.size(), 0, False
            )
        return self.undef_val

    cdef int32_t _translate_place(self, int32_t pid, int32_t block):
        cdef PlaceInfo* p = &self.src.places[pid]
        cdef int32_t kind = p.kind
        cdef int32_t flags = p.flags
        cdef int32_t br = p.block_ref
        cdef int32_t iv = p.index_val
        cdef int32_t off = p.offset
        if kind == PLACE_DYNAMIC_BLOCK:
            br = self._translate(br, block)
        if iv >= 0:
            iv = self._translate(iv, block)
        key = (kind, flags, br, iv, off)
        cached = self.sp_intern.get(key)
        if cached is not None:
            return <int32_t>cached
        cdef int32_t spid = len(self.sp_kind)
        self.sp_kind.append(kind)
        self.sp_flags.append(flags)
        self.sp_block_ref.append(br)
        self.sp_index_val.append(iv)
        self.sp_offset.append(off)
        self.sp_intern[key] = spid
        return spid

    cdef int32_t _translate(self, int32_t src_vid, int32_t block):
        cdef Instr* ins = &self.src.instrs[src_vid]
        cdef int32_t op = ins.op
        cdef int32_t pid, kind, temp, spid, astart, nargs, k
        cdef vector[int32_t] args
        if op == OPX_CONST:
            return self._new_val0(OPX_CONST, ins.flags, block, ins.aux)
        if op == OPX_GET:
            pid = ins.aux
            kind = self.src.places[pid].kind
            if kind == PLACE_TEMP_SCALAR:
                temp = self.src.places[pid].block_ref
                return self._read_variable(temp, block)
            spid = self._translate_place(pid, block)
            return self._new_val0(OPX_GET, ins.flags, block, spid)
        if op == OPX_SET:
            raise AssertionError("OPX_SET in value position")
        astart = ins.arg_start
        nargs = ins.nargs
        if nargs > 0:
            args.reserve(nargs)
        for k in range(nargs):
            args.push_back(self._translate(<int32_t>self.src.args[astart + k], block))
        return self._new_valv(op, ins.flags, block, -1, args)

    # -- Braun value numbering --------------------------------------------

    cdef int32_t _resolve(self, int32_t v):
        # A dead phi uses its aux slot for the replacement instead of the source temp id.
        while v >= 0 and <size_t>v < self.vals.size() and self.vals[v].dead:
            v = self.vals[v].aux
        return v

    cdef int32_t _lookup_variable(self, int32_t temp, int32_t block) noexcept nogil:
        cdef khint_t it = kh_get_i64i32(self.cur_def, _ssa_def_key(temp, block))
        if it == self.cur_def.n_buckets:
            return -1
        return self.cur_def.vals[it]

    cdef void _write_variable(self, int32_t temp, int32_t block, int32_t v) except *:
        cdef int put_ret
        cdef khint_t it = kh_put_i64i32(self.cur_def, _ssa_def_key(temp, block), &put_ret)
        if put_ret < 0:
            raise MemoryError()
        self.cur_def.vals[it] = v

    cdef int32_t _new_phi(self, int32_t block, int32_t temp):
        return self._append_descriptor(OPX_PHI, 0, block, temp, -1, 0, True)

    cdef object _begin_read(self, int32_t temp, int32_t block):
        # Walk the predecessor chain and leaf cases of a variable read. Returns a
        # (value, frame) tuple: for a leaf, frame is None and value is the final
        # resolved read result (any single-pred chain already written); for a
        # multi-pred (sealed) block it creates the phi and returns value=-1 with a
        # not-yet-filled frame ``[temp, phi, block, chain, next_pred, []]`` whose
        # operand fill (and chain writes) _drain performs iteratively.
        cdef list chain = []
        cdef int32_t b = block
        cdef int32_t val, phi, limit, d
        cdef int32_t start, end, cb
        while True:
            val = self._lookup_variable(temp, b)
            if val >= 0:
                val = self._resolve(val)
                break
            if not <bint>self.sealed[b]:
                phi = self._new_phi(b, temp)
                self._write_variable(temp, b, phi)
                val = phi
                break
            # Above this limit, every predecessor path walks strictly
            # backwards in RPO through sealed blocks with no writes to temp.
            # If they must all reach the same dominator, read it directly.
            # The omitted phis all reduce to that value, even when it is an
            # incomplete loop phi. Let the normal read handle the boundary.
            limit = max(self.read_limit[b], _last_write_before(self.writes[temp], b))
            if limit < b:
                if self.dom.dominates(limit, b):
                    b = limit
                    continue
                d = self.dom.idom[b]
                if limit <= d < b:
                    # Cache intermediate steps when the limit itself does
                    # not dominate b, so repeated reads share the walk.
                    chain.append(b)
                    b = d
                    continue
            start = self.dom.pred_head[b]
            end = self.dom.pred_head[b + 1]
            if start == end:
                val = self._get_undef()
                self._write_variable(temp, b, val)
                break
            if end == start + 1 and b != self.entry:
                chain.append(b)
                b = self.dom.pred_src[start]
                continue
            # An entry block with incoming edges is a loop header, and its edges cover only the
            # paths that loop back in, never the one that fell in from outside -- so it is a
            # merge even at one edge. Walking that sole pred as a chain instead would take the
            # back edge's value for the entry path too, and cycle forever if the pred chain
            # leads back here.
            phi = self._new_phi(b, temp)
            self._write_variable(temp, b, phi)
            return (-1, [temp, phi, b, chain, start, []])
        for cb in chain:
            self._write_variable(temp, cb, val)
        return (val, None)

    cdef int32_t _read_variable(self, int32_t temp, int32_t block):
        # Iterative Braun value read (explicit frame stack instead of the
        # readVariable/addPhiOperands mutual recursion), so a deep chain of join
        # blocks cannot overflow the native C stack.
        cdef object res = self._begin_read(temp, block)
        if res[1] is None:
            return <int32_t>res[0]
        return self._drain(<list>res[1])

    cdef void _fill_phi(self, int32_t temp, int32_t phi):
        # Fill an already-created (incomplete, sealed-block) phi's operands. Used by
        # _seal; a seal frame (chain is None) does not resolve-write the phi's block.
        cdef int32_t block = self.vals[phi].block
        self._drain([temp, phi, block, None, self.dom.pred_head[block], []])

    cdef int32_t _drain(self, list root):
        # Each frame owns an existing phi. Read predecessors in order, completing child frames
        # before their parents. Read frames (chain is not None) also write the resolved value to
        # the phi's block and predecessor chain. Seal frames leave those definitions unchanged.
        cdef list stack = [root]
        cdef int32_t have_val = 0
        cdef int32_t child = 0
        cdef list f, chain, ops
        cdef int32_t temp, phi, blk, pidx, end, p, cb, val, o, ro
        cdef object res
        cdef bint suspended
        while stack:
            f = <list>stack[len(stack) - 1]
            temp = <int32_t>f[0]
            phi = <int32_t>f[1]
            blk = <int32_t>f[2]
            chain = f[3]
            pidx = <int32_t>f[4]
            end = self.dom.pred_head[blk + 1]
            ops = <list>f[5]
            if have_val:
                ops.append(child)
                have_val = 0
            suspended = False
            while pidx < end:
                p = self.dom.pred_src[pidx]
                res = self._begin_read(temp, p)
                if res[1] is None:
                    ops.append(<int32_t>res[0])
                    pidx += 1
                    continue
                # child multi-pred read: suspend and resume at the next pred once it
                # completes (its value is appended via have_val on resume).
                f[4] = pidx + 1
                stack.append(<list>res[1])
                suspended = True
                break
            if suspended:
                continue
            if blk == self.entry and end > self.dom.pred_head[blk]:
                # No edge carries the path that fell into the entry block from outside, and on
                # it the temp is unwritten: give that path its UNDEF operand FIRST, where the
                # pre-header edge _compact prepends will look for it. A phi left holding only
                # the back edge's operand collapses, taking the entry path's value with it.
                ops.insert(0, self._get_undef())
            self._set_phi_args(phi, ops)
            self._try_remove_trivial(phi)
            if not self.vals[phi].dead:
                # Only a surviving phi can be revisited, and only a phi
                # operand can later acquire a different representative.
                for o in ops:
                    ro = self._resolve(o)
                    if ro != phi and self.vals[ro].op == OPX_PHI:
                        self.phi_users.setdefault(ro, set()).add(phi)
            if chain is not None:
                val = self._resolve(phi)
                self._write_variable(temp, blk, val)
                for cb in chain:
                    self._write_variable(temp, cb, val)
                child = val
            else:
                child = phi
            have_val = 1
            stack.pop()
        return child

    cdef void _try_remove_trivial(self, int32_t phi):
        # Braun trivial-phi removal: a phi collapses only when it has at most one
        # distinct operand besides self-references. UNDEF is treated as a NORMAL
        # distinct operand here -- deliberately NOT skipped. Collapsing
        # phi(UNDEF, v) -> v is only sound when the UNDEF path is provably dead,
        # which construction cannot prove; skipping UNDEF instead would mis-fold
        # *live* uninitialized merges (a loop preheader, or an untaken switch arm)
        # to v, diverging from the oracle, and -- for a loop back-edge v --
        # produce a value-graph cycle / def-before-use arena. Keeping the phi
        # is always sound; the provably-dead collapse lives in SCCP, which
        # drops the UNDEF operand's incoming edge via edge executability.
        # A header phi in the entry block reaches here with its entry-path UNDEF
        # already in place (_drain), so it is no more collapsible than any other:
        # every uninitialized merge keeps its phi, and ``undef_widened`` /
        # ``_ssa_undef`` are therefore empty on every path out of build_ssa.
        cdef list worklist = [phi]
        cdef int32_t p, o, r, same, u, start, nargs, k
        cdef bint trivial
        while worklist:
            p = <int32_t>worklist.pop()
            if self.vals[p].dead:
                continue
            if self.vals[p].op != OPX_PHI:
                continue
            same = -1
            trivial = True
            start = self.vals[p].arg_start
            nargs = self.vals[p].nargs
            for k in range(nargs):
                o = self.operands[start + k]
                r = self._resolve(<int32_t>o)
                if r == p or r == same:
                    continue
                if same != -1:
                    trivial = False
                    break
                same = r
            if not trivial:
                continue
            if same == -1:
                # phi refers only to itself (unreachable) -> UNDEF.
                same = self._get_undef()
            self.vals[p].aux = same
            self.vals[p].dead = 1
            users = self.phi_users.pop(p, None)
            if users:
                for u in users:
                    if self.vals[u].dead:
                        continue
                    # The replacement can itself be a user. Recheck it
                    # now that one of its operands has become a self-edge.
                    if u != same and self.vals[same].op == OPX_PHI:
                        self.phi_users.setdefault(same, set()).add(u)
                    worklist.append(u)

    cdef void _seal(self, int32_t block):
        self.sealed[block] = 1
        # All phis created while this block was open are incomplete.
        # Filling them can create additional, already complete phis.
        cdef list phis = self.block_phis[block]
        cdef int32_t i, phi
        for i in range(len(phis)):
            phi = phis[i]
            self._fill_phi(self.vals[phi].aux, phi)

    # -- fill a block: process its source statement roots + test ----------

    cdef void _fill(self, int32_t block):
        cdef int32_t istart = self.src.blocks[block].instr_start
        cdef int32_t icount = self.src.blocks[block].instr_count
        cdef int32_t i, op, pid, kind, rhs, v, temp, spid, tv
        for i in range(istart, istart + icount):
            if not (self.src.instrs[i].flags & FLAG_STMT_ROOT):
                continue
            op = self.src.instrs[i].op
            if op == OPX_SET:
                pid = self.src.instrs[i].aux
                kind = self.src.places[pid].kind
                rhs = <int32_t>self.src.args[self.src.instrs[i].arg_start]
                if kind == PLACE_TEMP_SCALAR:
                    v = self._translate(rhs, block)
                    temp = self.src.places[pid].block_ref
                    self._write_variable(temp, block, v)
                    if self.writes[temp].empty() or self.writes[temp].back() != block:
                        self.writes[temp].push_back(block)
                else:
                    if kind == PLACE_DYNAMIC_BLOCK or self.src.places[pid].index_val >= 0:
                        spid = self._translate_place(pid, block)
                        v = self._translate(rhs, block)
                    else:
                        v = self._translate(rhs, block)
                        spid = self._translate_place(pid, block)
                    self._new_val1(OPX_SET, FLAG_SIDE_EFFECT | FLAG_PINNED | FLAG_STMT_ROOT, block, spid, v)
            else:
                v = self._translate(i, block)
                self.vals[v].flags = <uint8_t>(self.vals[v].flags | FLAG_STMT_ROOT)
        tv = self.src.blocks[block].test_val
        if tv >= 0:
            self.block_test[block] = self._translate(tv, block)
        else:
            self.block_test[block] = -1

    cdef void _run(self):
        # The Braun read path is explicit-stack iteration (_begin_read/_drain), so
        # deep CFGs cannot overflow the C stack.
        cdef int32_t b
        cdef size_t i
        for b in range(self.nb):
            self._fill(b)
            for i in range(self.seal_after[b].size()):
                self._seal(self.seal_after[b][i])

    # -- compact loose SSA into a fresh tight arena Func -------------------

    cdef Func _compact(self):
        cdef Func src = self.src
        cdef Func dst = Func()
        cdef int32_t nb = self.nb
        cdef int32_t b, v, ni, k, o

        # A surviving entry-block phi carries an operand for the implicit entry path (_drain),
        # which no source edge represents. Materialize that path as a pre-header block so the
        # arena keeps its one-operand-per-incoming-edge contract; every source block then shifts
        # by ``off``, and the UNDEF moves into the pre-header to keep dominating the edge it
        # feeds. Nothing the frontend produces today needs one: without such a phi off is 0 and
        # the arena is built exactly as before.
        cdef int32_t off = 0
        for v in <list>self.block_phis[self.entry]:
            if not self.vals[v].dead:
                off = 1  # implies undef_val >= 0: the phi's first operand is the UNDEF
                break
        cdef int32_t nbd = nb + off

        # Per-block emission order: [undef in entry] + live phis + live values.
        cdef list order = [[] for _ in range(nbd)]
        cdef list ob
        if off:
            (<list>order[0]).append(self.undef_val)
        for b in range(nb):
            ob = order[b + off]
            if off == 0 and b == self.entry and self.undef_val >= 0:
                ob.append(self.undef_val)
            for v in <list>self.block_phis[b]:
                if not self.vals[v].dead:
                    ob.append(v)
            for v in <list>self.block_values[b]:
                if not self.vals[v].dead:
                    ob.append(v)

        # Dense loose value IDs index this remapping directly. Guarded lookups reject missing
        # mappings even when Cython bounds checks are disabled.
        cdef list newidx = [-1] * self.vals.size()
        cdef list block_start = [0] * nbd
        cdef int32_t next_idx = 0
        cdef int32_t total_args = 0
        for b in range(nbd):
            block_start[b] = next_idx
            for v in <list>order[b]:
                newidx[v] = next_idx
                next_idx += 1
                total_args += self.vals[v].nargs
        cdef int32_t total_instrs = next_idx

        # Places (remap dynamic block_ref / index_val loose vids to new indices).
        cdef int32_t npl = len(self.sp_kind)
        cdef int32_t spid, kind
        cdef int32_t br, iv
        for spid in range(npl):
            kind = <int32_t>self.sp_kind[spid]
            br = <int32_t>self.sp_block_ref[spid]
            iv = <int32_t>self.sp_index_val[spid]
            if kind == PLACE_DYNAMIC_BLOCK:
                br = _mapped_ssa_index(newidx, self._resolve(br))
            if iv >= 0:
                iv = _mapped_ssa_index(newidx, self._resolve(iv))
            _add_place(dst, <uint8_t>kind, <uint8_t>self.sp_flags[spid], br, iv, <int32_t>self.sp_offset[spid])

        # consts + temps carry over 1:1 (const/temp ids stay valid).
        if src.n_consts > 0:
            dst.consts = <double*>malloc(<size_t>src.n_consts * sizeof(double))
            if dst.consts == NULL:
                raise MemoryError()
            memcpy(dst.consts, src.consts, <size_t>src.n_consts * sizeof(double))
        dst.n_consts = src.n_consts
        dst.cap_consts = src.n_consts
        dst._rebuild_const_intern()
        if src.n_temps > 0:
            dst.temps = <TempInfo*>malloc(<size_t>src.n_temps * sizeof(TempInfo))
            if dst.temps == NULL:
                raise MemoryError()
            memcpy(dst.temps, src.temps, <size_t>src.n_temps * sizeof(TempInfo))
        dst.n_temps = src.n_temps
        dst.cap_temps = src.n_temps
        dst.names = list(src.names)
        dst._temp_intern = dict(src._temp_intern)
        dst._block_enum_by_id = dict(src._block_enum_by_id)
        dst.blocks_type = src.blocks_type
        dst.callback = src.callback
        dst._block_map = dict(src._block_map)

        # blocks + instrs + args.
        dst.blocks = <BlockInfo*>malloc(<size_t>(nbd if nbd > 0 else 1) * sizeof(BlockInfo))
        if dst.blocks == NULL:
            raise MemoryError()
        dst.n_blocks = nbd
        dst.cap_blocks = nbd
        dst.entry_block = 0 if off else self.entry
        dst.is_ssa = True

        dst.instrs = <Instr*>malloc(<size_t>(total_instrs if total_instrs > 0 else 1) * sizeof(Instr))
        dst.args = <uint32_t*>malloc(<size_t>(total_args if total_args > 0 else 1) * sizeof(uint32_t))
        if dst.instrs == NULL or dst.args == NULL:
            raise MemoryError()
        dst.n_instrs = total_instrs
        dst.cap_instrs = total_instrs
        dst.n_args = total_args
        dst.cap_args = total_args

        cdef int32_t arg_cursor = 0
        cdef int32_t op, flags, aux, nargs, nphi, tv, phi_first, sb, raw_arg_start
        for b in range(nbd):
            ob = order[b]
            dst.blocks[b].instr_start = <int32_t>block_start[b]
            dst.blocks[b].instr_count = len(ob)
            dst.blocks[b].rpo = b
            dst.blocks[b].idom = -1
            # phis are the contiguous OPX_PHI run (after any leading OPX_UNDEF).
            nphi = 0
            phi_first = -1
            for v in ob:
                if self.vals[v].op == OPX_PHI:
                    if phi_first == -1:
                        phi_first = <int32_t>newidx[v]
                    nphi += 1
            dst.blocks[b].phi_count = nphi
            dst.blocks[b].phi_start = phi_first if phi_first != -1 else dst.blocks[b].instr_start
            for v in ob:
                ni = <int32_t>newidx[v]
                op = self.vals[v].op
                flags = self.vals[v].flags
                aux = self.vals[v].aux
                raw_arg_start = self.vals[v].arg_start
                nargs = self.vals[v].nargs
                # Phi operand counts (one per predecessor) are built here, not via
                # the marshal-guarded _emit, so guard the same int16 nargs field.
                if nargs > 32767:
                    raise ValueError(
                        f"instruction operand count {nargs} exceeds the int16 limit (32767); "
                        f"the arena stores nargs as int16"
                    )
                dst.instrs[ni].op = <uint16_t>op
                dst.instrs[ni].flags = <uint8_t>flags
                dst.instrs[ni].block = b
                dst.instrs[ni].arg_start = arg_cursor
                dst.instrs[ni].nargs = <int16_t>nargs
                dst.instrs[ni].aux = aux
                for k in range(nargs):
                    o = self.operands[raw_arg_start + k]
                    dst.args[arg_cursor] = <uint32_t>_mapped_ssa_index(
                        newidx, self._resolve(o)
                    )
                    arg_cursor += 1
            sb = b - off
            tv = <int32_t>self.block_test[sb] if sb >= 0 else -1
            if tv >= 0:
                dst.blocks[b].test_val = _mapped_ssa_index(newidx, self._resolve(tv))
            else:
                dst.blocks[b].test_val = -1

        # edges: the source topology, shifted by ``off`` blocks, plus the pre-header's
        # unconditional edge. That edge takes index 0, so it is the first incoming edge of the
        # old entry block and pairs with the UNDEF operand _drain put first.
        cdef int32_t ne = src.n_edges + off
        cdef int32_t e
        dst.edges = <Edge*>malloc(<size_t>(ne if ne > 0 else 1) * sizeof(Edge))
        if dst.edges == NULL:
            raise MemoryError()
        if off:
            dst.edges[0].src = 0
            dst.edges[0].dst = self.entry + 1
            dst.edges[0].cond_kind = EDGE_COND_NONE
            dst.edges[0].cond_is_int = 0
            dst.edges[0].cond = 0.0
            for e in range(src.n_edges):
                dst.edges[e + 1] = src.edges[e]
                dst.edges[e + 1].src = src.edges[e].src + 1
                dst.edges[e + 1].dst = src.edges[e].dst + 1
            dst.blocks[0].edge_start = 0
            dst.blocks[0].edge_count = 1
        elif src.n_edges > 0:
            # src.edges is NULL for a branch-free single-block callback; memcpy
            # with a NULL src is UB even for n == 0, so guard like the other copies.
            memcpy(dst.edges, src.edges, <size_t>src.n_edges * sizeof(Edge))
        dst.n_edges = ne
        dst.cap_edges = ne
        for b in range(nb):
            dst.blocks[b + off].edge_start = src.blocks[b].edge_start + off
            dst.blocks[b + off].edge_count = src.blocks[b].edge_count

        dst.undef_val = _mapped_ssa_index(newidx, self.undef_val) if self.undef_val >= 0 else -1

        # UNDEF-widened values (mapped to final indices) so verify() tolerates
        # their dead-path-relaxed uses; carried for downstream passes too.
        cdef set widened = set()
        cdef int32_t wv
        for wv in self.undef_widened:
            widened.add(_mapped_ssa_index(newidx, self._resolve(wv)))
        dst._ssa_undef = widened

        return dst


cdef PlaceInfo* _grow_places(PlaceInfo* buf, int32_t* cap, int32_t need) except NULL:
    cdef int32_t nc
    cdef PlaceInfo* p
    if need <= cap[0]:
        return buf
    nc = cap[0] if cap[0] > 0 else 8
    while nc < need:
        nc *= 2
    p = <PlaceInfo*>realloc(buf, <size_t>nc * sizeof(PlaceInfo))
    if p == NULL:
        raise MemoryError()
    cap[0] = nc
    return p


cdef int32_t _add_place(Func dst, uint8_t kind, uint8_t flags, int32_t block_ref,
                        int32_t index_val, int32_t offset) except -1:
    cdef int32_t pid = dst.n_places
    dst.places = _grow_places(dst.places, &dst.cap_places, pid + 1)
    dst.places[pid].kind = kind
    dst.places[pid].flags = flags
    dst.places[pid].block_ref = block_ref
    dst.places[pid].index_val = index_val
    dst.places[pid].offset = offset
    dst.n_places = pid + 1
    return pid


cdef Func build_ssa(Func func):
    """Construct value-based SSA over ``func`` (Braun); returns a fresh SSA Func."""
    cdef _SSABuilder builder = _SSABuilder(func)
    builder._run()
    return builder._compact()


def run_ssa(entry, mode=None, callback=None):
    """marshal_in -> cfg_cleanup -> build_ssa -> to_basic_blocks (SSA inspection)."""
    cdef Func func = cfg_cleanup(<Func>marshal_in(entry, mode, callback), False)
    cdef Func ssa = build_ssa(func)
    ssa.verify()
    return to_basic_blocks(ssa)


# ==========================================================================
# Out-of-SSA -- naive, correctness-first de-SSA.
#
# Every SSA value is materialized to a fresh size-1 temp (except constants, which
# inline, single-use same-block pure values, which fold into their consumer, and
# the shared UNDEF value, which lowers to ONE shared never-written temp). Phis
# become parallel copies at the predecessor's exit -- placed at the end of the
# predecessor when it has a single distinct successor, else on a freshly split
# critical edge; a self-edge is always split so a conditional self-loop's test
# still reads the pre-copy (current-iteration) phi values -- and the parallel
# copies are sequentialized (fresh temps break cycles, e.g. a swap
# phi(a<-b, b<-a)). No coalescing / treeify: this is the correctness-first de-SSA
# used by the debug/inspection entry points (run_unssa / run_midend* /
# debug_run's ``unssa`` phase); the production pipeline lowers via
# ``lower_from_ssa`` (lower.pyx), which coalesces and treeifies. The output is a
# normal non-SSA arena Func (self-contained blocks, scalar temps as
# OPX_GET/OPX_SET, no phis) that lower.pyx / emit.pyx consume unchanged.
# ==========================================================================


def _seq_parallel_copies(list copies, make_fresh):
    """Sequentialize a parallel copy set (Boissinot et al.) with fresh cycle temps.

    ``copies`` is a list of ``(dst, src)`` with distinct ``dst`` keys (parallel
    semantics: all reads happen before all writes). ``make_fresh()`` yields a
    fresh temp key. Returns an ordered ``(dst, src)`` list for sequential
    execution. dst keys are temp ids (ints); src keys may be ints (temps) or
    tuples (const/undef leaves that are never dsts).
    """
    cdef list pcopy = [(d, s) for (d, s) in copies if d != s]
    cdef list result = []
    if not pcopy:
        return result
    src_set = set(s for (_d, s) in pcopy)
    loc = {}
    pred = {}
    to_do = []
    for (d, s) in pcopy:
        loc[s] = s
        pred[d] = s
        to_do.append(d)
    ready = [d for (d, s) in pcopy if d not in src_set]
    while to_do:
        while ready:
            d = ready.pop()
            if d not in pred:
                continue
            s = pred[d]
            c = loc[s]
            result.append((d, c))
            loc[s] = d
            del pred[d]
            if s == c and s in pred:
                ready.append(s)
        if not to_do:
            break
        d = to_do.pop()
        if d not in pred:
            continue
        if loc[pred[d]] != d:
            n = make_fresh()
            result.append((n, d))
            loc[d] = n
            ready.append(d)
        else:
            del pred[d]
    return result


cdef TempInfo* _grow_temps(TempInfo* buf, int32_t* cap, int32_t need) except NULL:
    cdef int32_t nc
    cdef TempInfo* p
    if need <= cap[0]:
        return buf
    nc = cap[0] if cap[0] > 0 else 8
    while nc < need:
        nc *= 2
    p = <TempInfo*>realloc(buf, <size_t>nc * sizeof(TempInfo))
    if p == NULL:
        raise MemoryError()
    cap[0] = nc
    return p


cdef class _UnSSA:
    cdef Func src
    cdef Func dst
    cdef int32_t nb
    cdef int32_t n_out
    # use analysis (per SSA value id)
    cdef list use_count
    cdef list inline_ok
    cdef list materialize
    cdef list drop
    cdef list value_temp        # per value -> dst temp id (-1 if none)
    # topology
    cdef list incoming          # per block -> edge ids (ascending == contract)
    cdef list edge_pos          # per edge -> its index in incoming[dst]
    cdef list distinct_succ     # per block -> sorted distinct successor blocks
    cdef list edge_split        # per edge -> split block id (-1 if not split)
    cdef list split_edge        # per split block -> its source edge id
    # temps / places
    cdef dict array_temp_map
    cdef dict scalar_place
    cdef int32_t undef_temp
    cdef int32_t undef_place
    cdef int32_t name_counter

    def __cinit__(self, Func src):
        self.src = src
        self.dst = Func()
        self.nb = src.n_blocks
        self.array_temp_map = {}
        self.scalar_place = {}
        self.undef_temp = -1
        self.undef_place = -1
        self.name_counter = 0
        cdef int32_t ni = src.n_instrs
        self.use_count = [0] * ni
        self.inline_ok = [True] * ni
        self.materialize = [False] * ni
        self.drop = [False] * ni
        self.value_temp = [-1] * ni
        cdef int32_t e, b
        self.incoming = [[] for _ in range(self.nb)]
        self.edge_pos = [0] * src.n_edges
        for e in range(src.n_edges):
            lst = <list>self.incoming[src.edges[e].dst]
            self.edge_pos[e] = len(lst)
            lst.append(e)
        cdef list ss = [set() for _ in range(self.nb)]
        for e in range(src.n_edges):
            (<set>ss[src.edges[e].src]).add(src.edges[e].dst)
        self.distinct_succ = [sorted(s) for s in ss]
        self.edge_split = [-1] * src.n_edges
        self.split_edge = []

    # -- use analysis ------------------------------------------------------

    def _record_use(self, int32_t v, int32_t ublock, bint is_phi):
        self.use_count[v] = <int32_t>self.use_count[v] + 1
        if is_phi or <int32_t>self.use_count[v] > 1 or ublock != <int32_t>self.src.instrs[v].block:
            self.inline_ok[v] = False

    def _gen_place_uses(self, int32_t pid, int32_t ublock):
        cdef int32_t kind = self.src.places[pid].kind
        if kind == PLACE_DYNAMIC_BLOCK:
            self._record_use(self.src.places[pid].block_ref, ublock, False)
        if self.src.places[pid].index_val >= 0:
            self._record_use(self.src.places[pid].index_val, ublock, False)

    def _analyze(self):
        cdef Func src = self.src
        cdef int32_t i, b, op, k, astart, nargs, e
        for i in range(src.n_instrs):
            op = src.instrs[i].op
            b = src.instrs[i].block
            if op == OPX_PHI:
                # operand uses live at the predecessor exit (per incoming edge).
                astart = src.instrs[i].arg_start
                for k in range(src.instrs[i].nargs):
                    e = <int32_t>(<list>self.incoming[b])[k]
                    self._record_use(<int32_t>src.args[astart + k], src.edges[e].src, True)
                continue
            if op == OPX_UNDEF or op == OPX_CONST:
                continue
            astart = src.instrs[i].arg_start
            nargs = src.instrs[i].nargs
            for k in range(nargs):
                self._record_use(<int32_t>src.args[astart + k], b, False)
            if op == OPX_GET or op == OPX_SET:
                self._gen_place_uses(src.instrs[i].aux, b)
        for b in range(src.n_blocks):
            if src.blocks[b].test_val >= 0:
                self._record_use(src.blocks[b].test_val, b, False)

        # Materialization decision.
        cdef int32_t flags
        cdef bint pure, side, pinned, inlinable
        for i in range(src.n_instrs):
            op = src.instrs[i].op
            if op == OPX_PHI or op == OPX_UNDEF or op == OPX_CONST:
                continue
            if src.instrs[i].flags & FLAG_STMT_ROOT:
                continue
            flags = src.instrs[i].flags
            side = (flags & FLAG_SIDE_EFFECT) != 0
            pinned = (flags & FLAG_PINNED) != 0
            pure = (flags & FLAG_PURE) != 0
            if <int32_t>self.use_count[i] == 0 and not side:
                self.drop[i] = True
                continue
            inlinable = pure and (not pinned) and (not side) and <int32_t>self.use_count[i] == 1 and <bint>self.inline_ok[i]
            self.materialize[i] = not inlinable

    # -- temps / places ----------------------------------------------------

    def _new_temp(self, int32_t size):
        cdef Func dst = self.dst
        cdef int32_t tid = dst.n_temps
        dst.temps = _grow_temps(dst.temps, &dst.cap_temps, tid + 1)
        cdef int32_t name_id = len(dst.names)
        dst.names.append(f"s{self.name_counter}")
        self.name_counter += 1
        dst.temps[tid].name_id = name_id
        dst.temps[tid].size = size
        dst.n_temps = tid + 1
        return tid

    def _scalar_place_of(self, int32_t temp):
        cached = self.scalar_place.get(temp)
        if cached is not None:
            return <int32_t>cached
        cdef int32_t pid = _add_place(self.dst, PLACE_TEMP_SCALAR, PLACE_WRITABLE, temp, -1, 0)
        self.scalar_place[temp] = pid
        return pid

    def _get_undef_place(self):
        if self.undef_place < 0:
            self.undef_temp = self._new_temp(1)
            self.undef_place = self._scalar_place_of(self.undef_temp)
        return self.undef_place

    def _map_array_temp(self, int32_t old):
        cached = self.array_temp_map.get(old)
        if cached is not None:
            return <int32_t>cached
        cdef Func dst = self.dst
        cdef int32_t tid = dst.n_temps
        dst.temps = _grow_temps(dst.temps, &dst.cap_temps, tid + 1)
        cdef int32_t name_id = len(dst.names)
        dst.names.append(self.src.names[self.src.temps[old].name_id])
        dst.temps[tid].name_id = name_id
        dst.temps[tid].size = self.src.temps[old].size
        dst.n_temps = tid + 1
        self.array_temp_map[old] = tid
        return tid

    def _new_place(self, int32_t src_pid, int32_t block):
        cdef Func src = self.src
        cdef int32_t kind = src.places[src_pid].kind
        cdef int32_t flags = src.places[src_pid].flags
        cdef int32_t br = src.places[src_pid].block_ref
        cdef int32_t iv = src.places[src_pid].index_val
        cdef int32_t off = src.places[src_pid].offset
        if kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
            br = self._map_array_temp(br)
        elif kind == PLACE_DYNAMIC_BLOCK:
            # If SSA collapsed the pointer to a compile-time constant block id
            # (a scalar temp holding a block id dissolved), lower it to a plain
            # real-block place -- a non-SSA BasicBlock cannot carry an IRConst as
            # its block.
            if src.instrs[br].op == OPX_CONST and _int32_block_const(src.consts[src.instrs[br].aux]):
                kind = PLACE_REAL_BLOCK
                br = <int32_t>(<int64_t>src.consts[src.instrs[br].aux])
                # Bake an index folded alongside the block id, as lower_from_ssa's fold does.
                _bake_const_index(src, &off, &iv)
                # Re-derive the now-known target's flags, as lower_from_ssa's fold does.
                flags = self.dst._folded_block_flags(br, iv < 0)
            else:
                br = self._emit_ref(br, block)
        if iv >= 0:
            iv = self._emit_ref(iv, block)
        return _add_place(self.dst, <uint8_t>kind, <uint8_t>flags, br, iv, off)

    # -- tree emission -----------------------------------------------------

    def _emit_ref(self, int32_t v, int32_t block):
        # A value in operand position -> a dst instruction id.
        cdef Func src = self.src
        cdef int32_t op = src.instrs[v].op
        if op == OPX_CONST:
            return self.dst._emit(OPX_CONST, src.instrs[v].flags, block, src.instrs[v].aux, [])
        if op == OPX_UNDEF:
            return self.dst._emit(OPX_GET, FLAG_PINNED, block, self._get_undef_place(), [])
        if op == OPX_PHI or <bint>self.materialize[v]:
            return self.dst._emit(OPX_GET, FLAG_PINNED, block, self._scalar_place_of(<int32_t>self.value_temp[v]), [])
        return self._emit_tree(v, block)

    def _emit_tree(self, int32_t v, int32_t block):
        # Build v's expression fresh (for a materialized def RHS or an inlined use).
        cdef Func src = self.src
        cdef int32_t op = src.instrs[v].op
        cdef int32_t astart, nargs, k, pid
        cdef list args
        if op == OPX_GET:
            pid = self._new_place(src.instrs[v].aux, block)
            return self.dst._emit(OPX_GET, src.instrs[v].flags, block, pid, [])
        astart = src.instrs[v].arg_start
        nargs = src.instrs[v].nargs
        args = [self._emit_ref(<int32_t>src.args[astart + k], block) for k in range(nargs)]
        return self.dst._emit(op, src.instrs[v].flags, block, -1, args)

    # -- phi copies --------------------------------------------------------

    def _make_cycle_temp(self):
        return self._new_temp(1)

    def _emit_copies(self, int32_t edge, int32_t block):
        cdef Func src = self.src
        cdef int32_t d = src.edges[edge].dst
        cdef int32_t k = <int32_t>self.edge_pos[edge]
        cdef int32_t pstart = src.blocks[d].phi_start
        cdef int32_t pcount = src.blocks[d].phi_count
        cdef int32_t pi, operand, opnd_op, dtemp
        cdef list copies = []
        for pi in range(pstart, pstart + pcount):
            operand = <int32_t>src.args[src.instrs[pi].arg_start + k]
            opnd_op = src.instrs[operand].op
            if opnd_op == OPX_CONST:
                skey = ("c", src.instrs[operand].aux, <int32_t>src.instrs[operand].flags)
            elif opnd_op == OPX_UNDEF:
                skey = ("u",)
            else:
                skey = <int32_t>self.value_temp[operand]
            dtemp = <int32_t>self.value_temp[pi]
            copies.append((dtemp, skey))
        cdef list seq = _seq_parallel_copies(copies, self._make_cycle_temp)
        cdef int32_t ref, dplace
        for dtemp, skey in seq:
            dplace = self._scalar_place_of(<int32_t>dtemp)
            if isinstance(skey, tuple):
                if skey[0] == "c":
                    ref = self.dst._emit(OPX_CONST, <int32_t>skey[2], block, <int32_t>skey[1], [])
                else:
                    ref = self.dst._emit(OPX_GET, FLAG_PINNED, block, self._get_undef_place(), [])
            else:
                ref = self.dst._emit(OPX_GET, FLAG_PINNED, block, self._scalar_place_of(<int32_t>skey), [])
            self.dst._emit(OPX_SET, FLAG_SIDE_EFFECT | FLAG_PINNED | FLAG_STMT_ROOT, block, dplace, [ref])

    # -- driver ------------------------------------------------------------

    def _plan(self):
        # Assign temps to phis + materialized values; plan critical-edge splits.
        cdef Func src = self.src
        cdef int32_t i, op, b, e, d
        for i in range(src.n_instrs):
            op = src.instrs[i].op
            if op == OPX_PHI:
                self.value_temp[i] = self._new_temp(1)
            elif op == OPX_CONST or op == OPX_UNDEF:
                continue
            elif src.instrs[i].flags & FLAG_STMT_ROOT:
                continue
            elif <bint>self.materialize[i]:
                self.value_temp[i] = self._new_temp(1)
        # Splits: an edge into a phi-block gets its own split block for the phi
        # copies when the source has >1 distinct successor, is a self-edge, or
        # carries a live test. The live-test arm is load-bearing: copies at a
        # tested block's end would run before the test's GET, so a test reading
        # (or resolving to) a successor phi would observe the next iteration's
        # value. A pure self-loop's test is control-dead, so splitting it is only
        # a normalization keeping verify() and lowering uniform.
        self.n_out = self.nb
        for b in range(src.n_blocks):
            for e in range(src.blocks[b].edge_start, src.blocks[b].edge_start + src.blocks[b].edge_count):
                d = src.edges[e].dst
                if src.blocks[d].phi_count > 0 and (len(<list>self.distinct_succ[b]) > 1 or d == b or src.blocks[b].test_val >= 0):
                    self.edge_split[e] = self.n_out
                    self.split_edge.append(e)
                    self.n_out += 1

    def build(self):
        cdef Func src = self.src
        cdef Func dst = self.dst
        self._analyze()
        self._plan()

        # consts carry over 1:1 (const ids stay valid for OPX_CONST aux).
        if src.n_consts > 0:
            dst.consts = <double*>malloc(<size_t>src.n_consts * sizeof(double))
            if dst.consts == NULL:
                raise MemoryError()
            memcpy(dst.consts, src.consts, <size_t>src.n_consts * sizeof(double))
        dst.n_consts = src.n_consts
        dst.cap_consts = src.n_consts
        dst._rebuild_const_intern()
        dst._block_enum_by_id = dict(src._block_enum_by_id)
        dst.blocks_type = src.blocks_type
        dst.callback = src.callback
        dst._block_map = dict(src._block_map)
        dst.is_ssa = False

        cdef int32_t n_out = self.n_out
        dst.blocks = <BlockInfo*>malloc(<size_t>(n_out if n_out > 0 else 1) * sizeof(BlockInfo))
        if dst.blocks == NULL:
            raise MemoryError()
        dst.n_blocks = n_out
        dst.cap_blocks = n_out
        dst.entry_block = src.entry_block

        cdef int32_t b, i, op, istart, tv, di, e
        # Original blocks: value materializations / roots, then phi copies, then test.
        for b in range(self.nb):
            istart = dst.n_instrs
            dst.blocks[b].instr_start = istart
            dst.blocks[b].phi_start = 0
            dst.blocks[b].phi_count = 0
            dst.blocks[b].rpo = b
            dst.blocks[b].idom = -1
            for i in range(src.blocks[b].instr_start, src.blocks[b].instr_start + src.blocks[b].instr_count):
                op = src.instrs[i].op
                if op == OPX_PHI or op == OPX_CONST or op == OPX_UNDEF:
                    continue
                if src.instrs[i].flags & FLAG_STMT_ROOT:
                    if op == OPX_SET:
                        pid = src.instrs[i].aux
                        if src.places[pid].kind == PLACE_DYNAMIC_BLOCK or src.places[pid].index_val >= 0:
                            pid = self._new_place(pid, b)
                            val = self._emit_ref(<int32_t>src.args[src.instrs[i].arg_start], b)
                        else:
                            val = self._emit_ref(<int32_t>src.args[src.instrs[i].arg_start], b)
                            pid = self._new_place(pid, b)
                        dst._emit(OPX_SET, src.instrs[i].flags, b, pid, [val])
                    else:
                        # bare side-effecting root (operands emitted then the op).
                        self._emit_tree_root(i, b)
                elif <bint>self.drop[i]:
                    continue
                elif <bint>self.materialize[i]:
                    val = self._emit_tree(i, b)
                    dst._emit(OPX_SET, FLAG_SIDE_EFFECT | FLAG_PINNED | FLAG_STMT_ROOT, b,
                              self._scalar_place_of(<int32_t>self.value_temp[i]), [val])
            # phi copies at the end of b for a single-successor phi target;
            # self-edges and edges out of tested blocks are split (see _plan),
            # so their copies go on the split block, past b's test.
            if len(<list>self.distinct_succ[b]) == 1:
                di = <int32_t>(<list>self.distinct_succ[b])[0]
                if di != b and src.blocks[di].phi_count > 0 and src.blocks[b].test_val < 0:
                    # representative edge b -> di (parallel edges carry equal operands).
                    e = self._first_edge(b, di)
                    self._emit_copies(e, b)
            tv = src.blocks[b].test_val
            if tv >= 0:
                dst.blocks[b].test_val = self._emit_ref(tv, b)
            else:
                dst.blocks[b].test_val = -1
            dst.blocks[b].instr_count = dst.n_instrs - istart

        # Split blocks: just the phi copies for their edge, then jump to dst.
        for si in range(len(self.split_edge)):
            b = self.nb + si
            e = <int32_t>self.split_edge[si]
            istart = dst.n_instrs
            dst.blocks[b].instr_start = istart
            dst.blocks[b].phi_start = 0
            dst.blocks[b].phi_count = 0
            dst.blocks[b].rpo = b
            dst.blocks[b].idom = -1
            self._emit_copies(e, b)
            dst.blocks[b].test_val = -1
            dst.blocks[b].instr_count = dst.n_instrs - istart

        # Edges (contiguous per output block).
        for b in range(self.nb):
            dst.blocks[b].edge_start = dst.n_edges
            for e in range(src.blocks[b].edge_start, src.blocks[b].edge_start + src.blocks[b].edge_count):
                if <int32_t>self.edge_split[e] >= 0:
                    dst._push_edge(b, <int32_t>self.edge_split[e], self._edge_cond(e))
                else:
                    dst._push_edge(b, src.edges[e].dst, self._edge_cond(e))
            dst.blocks[b].edge_count = dst.n_edges - dst.blocks[b].edge_start
        for si in range(len(self.split_edge)):
            b = self.nb + si
            e = <int32_t>self.split_edge[si]
            dst.blocks[b].edge_start = dst.n_edges
            dst._push_edge(b, src.edges[e].dst, None)
            dst.blocks[b].edge_count = dst.n_edges - dst.blocks[b].edge_start

        return dst

    def _emit_tree_root(self, int32_t v, int32_t block):
        cdef Func src = self.src
        cdef int32_t astart = src.instrs[v].arg_start
        cdef int32_t nargs = src.instrs[v].nargs
        cdef int32_t k
        cdef list args = [self._emit_ref(<int32_t>src.args[astart + k], block) for k in range(nargs)]
        cdef int32_t r = self.dst._emit(src.instrs[v].op, src.instrs[v].flags, block, -1, args)
        self.dst.instrs[r].flags = <uint8_t>(self.dst.instrs[r].flags | FLAG_STMT_ROOT)

    def _first_edge(self, int32_t b, int32_t d):
        cdef int32_t e
        for e in range(self.src.blocks[b].edge_start, self.src.blocks[b].edge_start + self.src.blocks[b].edge_count):
            if self.src.edges[e].dst == d:
                return e
        return -1

    def _edge_cond(self, int32_t e):
        if self.src.edges[e].cond_kind == EDGE_COND_NONE:
            return None
        if self.src.edges[e].cond_is_int:
            return int(self.src.edges[e].cond)
        return float(self.src.edges[e].cond)


cdef Func out_of_ssa(Func func):
    """Lower an SSA Func back to non-SSA form (naive split-edges + parallel copies)."""
    cdef _UnSSA u = _UnSSA(func)
    return <Func>u.build()


def run_unssa(entry, mode=None, callback=None):
    """marshal_in -> cfg_cleanup -> build_ssa -> out_of_ssa -> to_basic_blocks."""
    cdef Func func = cfg_cleanup(<Func>marshal_in(entry, mode, callback), False)
    cdef Func ssa = build_ssa(func)
    ssa.verify()
    cdef Func lowered = out_of_ssa(ssa)
    lowered.verify()
    return to_basic_blocks(lowered)


# ==========================================================================
# Mid-end core: SCCP -> simplify/GVN -> DCE, driven once (or twice) per round.
#
# All three passes operate on the value-based SSA arena produced by ``build_ssa``
# and leave it in valid SSA form (verify()-green), so ``out_of_ssa`` consumes the
# optimized arena unchanged. SCCP and DCE produce fresh compacted arenas (via the
# shared ``_build_compacted`` rebuilder); GVN rewrites operands in place.
#
# The passes run under the GIL (like ``build_ssa`` / ``out_of_ssa``), using
# Python working state.
# ==========================================================================

cdef inline uint64_t _dbits(double d) noexcept nogil:
    # Bit pattern with a single canonical quiet-NaN, so lattice equality is
    # bitwise (preventing NaN-through-a-loop-phi nontermination) and -0.0 stays
    # distinct from +0.0. memcpy (not a pointer cast) so the type-pun is
    # well-defined under strict aliasing in the -O2/-O3 release wheels.
    cdef uint64_t bits
    if d != d:
        return <uint64_t>0x7FF8000000000000
    memcpy(&bits, &d, sizeof(bits))
    return bits


cdef inline double _bits_to_d(uint64_t b) noexcept nogil:
    cdef double d
    memcpy(&d, &b, sizeof(d))
    return d


cdef enum:
    _LAT_TOP = 0      # nothing known yet (UNDEF)
    _LAT_CONST = 1    # a single f64
    _LAT_SET = 2      # a small (<=100) set of f64 (branch-correlated)
    _LAT_BOTTOM = 3   # not-a-constant (NAC)


# --------------------------------------------------------------------------
# Structural boolean-ness (value is provably 0/1) -- shared by the SCCP And/Or
# short-circuit exception and the GVN Not(Not(b)) identity. Fixpoint over:
# const +0/1, comparisons, Not, If with boolean arms, And/Or/phi of boolean values.
# --------------------------------------------------------------------------

cdef list _compute_bool(Func f):
    cdef int32_t n = f.n_instrs
    cdef list isb = [False] * n
    cdef int32_t i, op, a, k, astart, nargs
    cdef bint changed = True
    cdef bint bval
    cdef double cv
    while changed:
        changed = False
        for i in range(n):
            if <bint>isb[i]:
                continue
            op = f.instrs[i].op
            bval = False
            if op == OPX_CONST:
                cv = f.consts[f.instrs[i].aux]
                if (cv == 0.0 and not signbit(cv)) or cv == 1.0:
                    bval = True
            elif (op == OP_Equal or op == OP_NotEqual or op == OP_Greater
                  or op == OP_GreaterOr or op == OP_Less or op == OP_LessOr or op == OP_Not):
                bval = True
            elif op == OP_If and f.instrs[i].nargs == 3:
                astart = f.instrs[i].arg_start
                bval = <bint>isb[<int32_t>f.args[astart + 1]] and <bint>isb[<int32_t>f.args[astart + 2]]
            elif op == OP_And or op == OP_Or or op == OPX_PHI:
                bval = True
                astart = f.instrs[i].arg_start
                nargs = f.instrs[i].nargs
                for k in range(nargs):
                    a = <int32_t>f.args[astart + k]
                    if not <bint>isb[a]:
                        bval = False
                        break
            if bval:
                isb[i] = True
                changed = True
    return isb


# --------------------------------------------------------------------------
# SCCP -- Wegman-Zadeck sparse conditional constant propagation.
# --------------------------------------------------------------------------

cdef class _SCCP:
    cdef Func f
    cdef list lk            # per vid: lattice kind
    cdef list lc            # per vid: const double (kind==CONST)
    cdef list ls            # per vid: frozenset[int] of canon-bits (kind==SET)
    cdef list is_bool
    cdef uint8_t* executable    # [n_edges]
    cdef uint8_t* reached       # [n_blocks]
    cdef list use_of            # per vid: list[int]; >=0 value user, <0 encodes -(block+1) test user
    cdef list incoming          # per block: list of edge ids (ascending == contract)
    cdef list flow_wl
    cdef list val_wl
    cdef list test_wl

    def __cinit__(self, Func f):
        self.f = f
        cdef int32_t n = f.n_instrs
        cdef int32_t nb = f.n_blocks
        cdef int32_t ne = f.n_edges
        self.lk = [_LAT_TOP] * n
        self.lc = [0.0] * n
        self.ls = [None] * n
        self.is_bool = _compute_bool(f)
        self.executable = <uint8_t*>calloc(ne if ne > 0 else 1, sizeof(uint8_t))
        self.reached = <uint8_t*>calloc(nb if nb > 0 else 1, sizeof(uint8_t))
        if self.executable == NULL or self.reached == NULL:
            raise MemoryError()
        self.flow_wl = []
        self.val_wl = []
        self.test_wl = []
        self.incoming = [[] for _ in range(nb)]
        cdef int32_t e, b, i, k, op, astart, nargs, a, pid, tv
        for e in range(ne):
            (<list>self.incoming[f.edges[e].dst]).append(e)
        # SSA def-use edges (value users + block-test users).
        self.use_of = [[] for _ in range(n)]
        for i in range(n):
            op = f.instrs[i].op
            if op == OPX_CONST or op == OPX_UNDEF:
                continue
            astart = f.instrs[i].arg_start
            nargs = f.instrs[i].nargs
            for k in range(nargs):
                a = <int32_t>f.args[astart + k]
                (<list>self.use_of[a]).append(i)
            if op == OPX_GET or op == OPX_SET:
                pid = f.instrs[i].aux
                if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
                    (<list>self.use_of[f.places[pid].block_ref]).append(i)
                if f.places[pid].index_val >= 0:
                    (<list>self.use_of[f.places[pid].index_val]).append(i)
        for b in range(nb):
            tv = f.blocks[b].test_val
            if tv >= 0:
                (<list>self.use_of[tv]).append(-(b + 1))

    def __dealloc__(self):
        free(self.executable)
        free(self.reached)

    # -- lattice helpers ---------------------------------------------------

    cdef bint _set_lat(self, int32_t v, int32_t kind, double cval, object sfz):
        cdef int32_t ok = <int32_t>self.lk[v]
        if ok == kind:
            if kind == _LAT_CONST:
                if _dbits(<double>self.lc[v]) == _dbits(cval):
                    return False
            elif kind == _LAT_SET:
                if self.ls[v] == sfz:
                    return False
            else:
                return False
        self.lk[v] = kind
        self.lc[v] = cval
        self.ls[v] = sfz
        return True

    cdef _propagate(self, int32_t v):
        cdef int32_t x
        for x in <list>self.use_of[v]:
            if x >= 0:
                self.val_wl.append(x)
            else:
                self.test_wl.append(-x - 1)

    cdef bint _bool_arg(self, int32_t v):
        if <bint>self.is_bool[v]:
            return True
        if <int32_t>self.lk[v] == _LAT_CONST:
            if <double>self.lc[v] == 0.0 or <double>self.lc[v] == 1.0:
                return True
        return False

    cdef bint _and_zero(self, int32_t a0, int32_t a1):
        if <int32_t>self.lk[a0] == _LAT_CONST and <double>self.lc[a0] == 0.0 and self._bool_arg(a1):
            return True
        if <int32_t>self.lk[a1] == _LAT_CONST and <double>self.lc[a1] == 0.0 and self._bool_arg(a0):
            return True
        return False

    cdef bint _or_one(self, int32_t a0, int32_t a1):
        if <int32_t>self.lk[a0] == _LAT_CONST and <double>self.lc[a0] == 1.0 and self._bool_arg(a1):
            return True
        if <int32_t>self.lk[a1] == _LAT_CONST and <double>self.lc[a1] == 1.0 and self._bool_arg(a0):
            return True
        return False

    # -- transfer function for a non-phi value -----------------------------

    cdef object _transfer(self, int32_t i):
        cdef Func f = self.f
        cdef int32_t op = f.instrs[i].op
        cdef int32_t astart = f.instrs[i].arg_start
        cdef int32_t n = f.instrs[i].nargs
        cdef int32_t k, a, kk, a0, a1
        cdef bint saw_bottom, saw_top
        cdef double stackbuf[16]
        cdef double* buf = stackbuf
        cdef int32_t nc
        cdef double r
        cdef int status
        cdef object result
        if op == OPX_CONST:
            return (_LAT_CONST, f.consts[f.instrs[i].aux], None)
        if op == OPX_UNDEF:
            # A read of a never-written scalar is a concrete unknown (the runtime
            # reads the shared never-written slot, e.g. -1.0), NOT optimistic TOP.
            # Treating it as BOTTOM keeps SCCP from folding a live phi(UNDEF, v)
            # merge to v; a *dead* UNDEF path is still pruned by edge executability
            # (its incoming edge is never marked), so the provably-dead collapse
            # the plan relies on is preserved.
            return (_LAT_BOTTOM, 0.0, None)
        if op == OPX_GET:
            return (_LAT_BOTTOM, 0.0, None)
        if op == OPX_SET:
            return None
        # --- policy exceptions, applied before the strict fold ---
        if op == OP_Multiply and n == 2:
            a0 = <int32_t>f.args[astart]
            a1 = <int32_t>f.args[astart + 1]
            # Fire only when the OTHER operand is not itself a known constant, so an
            # all-constant Multiply (e.g. 0 * inf, 0 * nan) falls through to the strict
            # fold_op path (which yields nan per IEEE) instead of being absorbed to 0.
            if (<int32_t>self.lk[a0] == _LAT_CONST and <double>self.lc[a0] == 0.0 and <int32_t>self.lk[a1] != _LAT_CONST) or \
               (<int32_t>self.lk[a1] == _LAT_CONST and <double>self.lc[a1] == 0.0 and <int32_t>self.lk[a0] != _LAT_CONST):
                return (_LAT_CONST, 0.0, None)
        if op == OP_And and n == 2:
            if self._and_zero(<int32_t>f.args[astart], <int32_t>f.args[astart + 1]):
                return (_LAT_CONST, 0.0, None)
        if op == OP_Or and n == 2:
            if self._or_one(<int32_t>f.args[astart], <int32_t>f.args[astart + 1]):
                return (_LAT_CONST, 1.0, None)
        # --- strict value semantics over the argument lattice ---
        saw_bottom = False
        saw_top = False
        nc = 0
        # 16-slot stack fast path; heap-fallback for wider variadic ops (large
        # Switch*) so >16-arg instances still fold rather than going BOTTOM.
        buf = stackbuf
        if n > 16:
            buf = <double*>malloc(<size_t>n * sizeof(double))
            if buf == NULL:
                return (_LAT_BOTTOM, 0.0, None)
        # try/finally so the heap buffer is always freed even if boxing r or
        # building the result tuple raises (mirrors kernels.pyx fold()).
        try:
            for k in range(n):
                a = <int32_t>f.args[astart + k]
                kk = <int32_t>self.lk[a]
                if kk == _LAT_BOTTOM or kk == _LAT_SET:
                    saw_bottom = True
                elif kk == _LAT_TOP:
                    saw_top = True
                else:
                    buf[nc] = <double>self.lc[a]
                    nc += 1
            if saw_bottom:
                result = (_LAT_BOTTOM, 0.0, None)
            elif saw_top:
                result = (_LAT_TOP, 0.0, None)
            elif op < OP_RUNTIME_COUNT and SONOLUS_OP_FOLDABLE[op] != 0:
                status = fold_op(<uint16_t>op, buf, n, &r)
                if status == FOLD_OK:
                    result = (_LAT_CONST, r, None)
                else:
                    result = (_LAT_BOTTOM, 0.0, None)
            else:
                result = (_LAT_BOTTOM, 0.0, None)
        finally:
            if n > 16:
                free(buf)
        return result

    cdef _eval_and_propagate(self, int32_t v):
        cdef object r = self._transfer(v)
        if r is None:
            return
        if self._set_lat(v, <int32_t>r[0], <double>r[1], r[2]):
            self._propagate(v)

    # -- phi meet over executable incoming edges ---------------------------

    cdef _meet_phi(self, int32_t p):
        cdef Func f = self.f
        cdef int32_t b = f.instrs[p].block
        cdef int32_t astart = f.instrs[p].arg_start
        cdef list inc = <list>self.incoming[b]
        cdef int32_t k, e, a, kk, ne
        cdef bint saw_bottom = False
        elems = {}
        for k in range(len(inc)):
            e = <int32_t>inc[k]
            if not self.executable[e]:
                continue
            a = <int32_t>f.args[astart + k]
            kk = <int32_t>self.lk[a]
            if kk == _LAT_TOP:
                continue
            if kk == _LAT_BOTTOM:
                saw_bottom = True
                break
            if kk == _LAT_CONST:
                elems[_dbits(<double>self.lc[a])] = <double>self.lc[a]
            else:
                for bits in <object>self.ls[a]:
                    elems[bits] = _bits_to_d(<uint64_t><object>bits)
        if saw_bottom:
            if self._set_lat(p, _LAT_BOTTOM, 0.0, None):
                self._propagate(p)
            return
        ne = len(elems)
        if ne == 0:
            return
        if ne == 1:
            for dv in elems.values():
                if self._set_lat(p, _LAT_CONST, <double>dv, None):
                    self._propagate(p)
                break
        elif ne <= 100:
            if self._set_lat(p, _LAT_SET, 0.0, frozenset(elems.keys())):
                self._propagate(p)
        else:
            if self._set_lat(p, _LAT_BOTTOM, 0.0, None):
                self._propagate(p)

    # -- edge marking ------------------------------------------------------

    cdef _mark_edge(self, int32_t e):
        if not self.executable[e]:
            self.flow_wl.append(e)

    cdef int32_t _select_edge(self, int32_t b, double c):
        cdef Func f = self.f
        cdef int32_t es = f.blocks[b].edge_start
        cdef int32_t ec = f.blocks[b].edge_count
        cdef int32_t e, none_e = -1
        for e in range(es, es + ec):
            if f.edges[e].cond_kind == EDGE_COND_VALUE:
                if f.edges[e].cond == c:
                    return e
            else:
                none_e = e
        return none_e

    cdef _mark_out_edges(self, int32_t b):
        cdef Func f = self.f
        cdef int32_t es = f.blocks[b].edge_start
        cdef int32_t ec = f.blocks[b].edge_count
        cdef int32_t tv = f.blocks[b].test_val
        cdef int32_t e, kind, taken
        cdef double c
        if ec == 0:
            return
        if tv < 0:
            for e in range(es, es + ec):
                self._mark_edge(e)
            return
        kind = <int32_t>self.lk[tv]
        if kind == _LAT_BOTTOM:
            for e in range(es, es + ec):
                self._mark_edge(e)
            return
        if kind == _LAT_TOP:
            return
        if kind == _LAT_CONST:
            taken = self._select_edge(b, <double>self.lc[tv])
            if taken >= 0:
                self._mark_edge(taken)
            return
        for bits in <object>self.ls[tv]:
            c = _bits_to_d(<uint64_t><object>bits)
            taken = self._select_edge(b, c)
            if taken >= 0:
                self._mark_edge(taken)

    cdef _visit_block_first(self, int32_t b):
        cdef Func f = self.f
        cdef int32_t istart = f.blocks[b].instr_start
        cdef int32_t icount = f.blocks[b].instr_count
        cdef int32_t i
        for i in range(istart, istart + icount):
            if f.instrs[i].op == OPX_PHI:
                continue
            self._eval_and_propagate(i)
        self._mark_out_edges(b)

    cdef _drain(self):
        cdef Func f = self.f
        cdef int32_t e, d, v, b, op, p, pstart, pcount
        while self.flow_wl or self.val_wl or self.test_wl:
            while self.flow_wl:
                e = <int32_t>self.flow_wl.pop()
                if self.executable[e]:
                    continue
                self.executable[e] = 1
                d = f.edges[e].dst
                pstart = f.blocks[d].phi_start
                pcount = f.blocks[d].phi_count
                for p in range(pstart, pstart + pcount):
                    self._meet_phi(p)
                if not self.reached[d]:
                    self.reached[d] = 1
                    self._visit_block_first(d)
            while self.val_wl:
                v = <int32_t>self.val_wl.pop()
                op = f.instrs[v].op
                if op == OPX_PHI:
                    if self.reached[f.instrs[v].block]:
                        self._meet_phi(v)
                else:
                    if self.reached[f.instrs[v].block]:
                        self._eval_and_propagate(v)
            while self.test_wl:
                b = <int32_t>self.test_wl.pop()
                if self.reached[b]:
                    self._mark_out_edges(b)

    cdef _resolve_top_tests(self):
        # A reached block whose test never resolved (stays TOP) or is BOTTOM but
        # somehow unmarked takes ALL out-edges conservatively; a CONST/SET test
        # that legitimately selected nothing (default-less miss) stays an exit.
        cdef Func f = self.f
        cdef int32_t b, es, ec, e, tv, kind
        cdef bint added, any_exec
        while True:
            added = False
            for b in range(f.n_blocks):
                if not self.reached[b]:
                    continue
                ec = f.blocks[b].edge_count
                if ec == 0:
                    continue
                es = f.blocks[b].edge_start
                any_exec = False
                for e in range(es, es + ec):
                    if self.executable[e]:
                        any_exec = True
                        break
                if any_exec:
                    continue
                tv = f.blocks[b].test_val
                kind = <int32_t>self.lk[tv] if tv >= 0 else -1
                if tv < 0 or kind == _LAT_BOTTOM or kind == _LAT_TOP:
                    for e in range(es, es + ec):
                        self.flow_wl.append(e)
                    added = True
            if added:
                self._drain()
            else:
                break

    cdef run(self):
        cdef int32_t entry = self.f.entry_block
        self.reached[entry] = 1
        self._visit_block_first(entry)
        self._drain()
        self._resolve_top_tests()

    # -- iterative RPO over the surviving (executable) subgraph ------------

    def _rpo(self, list succ):
        # Iterative DFS postorder, reversed. Avoids negative list indexing (broken
        # under release-mode wraparound=False) via explicit parallel stacks.
        cdef Func f = self.f
        cdef int32_t entry = f.entry_block
        cdef int32_t node, idx, ch, depth
        visited = [False] * f.n_blocks
        order = []
        node_stack = [entry]
        idx_stack = [0]
        visited[entry] = True
        while node_stack:
            depth = len(node_stack) - 1
            node = <int32_t>node_stack[depth]
            idx = <int32_t>idx_stack[depth]
            slist = <list>succ[node]
            if idx < len(slist):
                idx_stack[depth] = idx + 1
                ch = <int32_t>slist[idx]
                if not <bint>visited[ch]:
                    visited[ch] = True
                    node_stack.append(ch)
                    idx_stack.append(0)
            else:
                order.append(node)
                node_stack.pop()
                idx_stack.pop()
        order.reverse()
        return order

    # -- build the rebuild decisions from the fixpoint ---------------------

    def decisions(self):
        cdef Func f = self.f
        cdef int32_t nb = f.n_blocks
        cdef int32_t ne = f.n_edges
        cdef int32_t e, b, bi, i, op, es, ec, tv, kind, si, mi
        cdef double cv
        keep_edge = [False] * ne
        for e in range(ne):
            if self.executable[e] and self.reached[f.edges[e].src] and self.reached[f.edges[e].dst]:
                keep_edge[e] = True
        # RPO over kept edges (deterministic: unconditional last, then by cond).
        succ = [[] for _ in range(nb)]
        for b in range(nb):
            if not self.reached[b]:
                continue
            es = f.blocks[b].edge_start
            ec = f.blocks[b].edge_count
            items = []
            for e in range(es, es + ec):
                if keep_edge[e]:
                    if f.edges[e].cond_kind == EDGE_COND_NONE:
                        items.append((1, 0.0, f.edges[e].dst))
                    else:
                        items.append((0, f.edges[e].cond, f.edges[e].dst))
            items.sort()
            succ[b] = [it[2] for it in items]
        order = self._rpo(succ)
        keep_instr = [False] * f.n_instrs
        for b in order:
            bi = <int32_t>b
            es = f.blocks[bi].instr_start
            ec = f.blocks[bi].instr_count
            for i in range(es, es + ec):
                keep_instr[i] = True
        # Const-valued value instrs become OPX_CONST (their uses see the const).
        const_override = {}
        for b in order:
            bi = <int32_t>b
            es = f.blocks[bi].instr_start
            ec = f.blocks[bi].instr_count
            for i in range(es, es + ec):
                if <int32_t>self.lk[i] != _LAT_CONST:
                    continue
                op = f.instrs[i].op
                if op == OPX_CONST or op == OPX_PHI or op == OPX_UNDEF or op == OPX_GET or op == OPX_SET:
                    continue
                if f.instrs[i].flags & FLAG_STMT_ROOT:
                    continue
                cv = <double>self.lc[i]
                if cv == 0.0 and signbit(cv):
                    # Do NOT materialize a folded -0.0 as a standalone constant.
                    # -0.0 is unrepresentable across the boundary: the Python
                    # IRConst cache collapses -0.0 -> +0.0 at construction (export /
                    # re-marshal), and emission int-demotes integral floats to int 0
                    # (emit.pyx ``_emit_numeric``). A materialized -0.0 would therefore
                    # ship as +0.0, diverging from the *unfolded* path where the runtime
                    # computes e.g. 0 / -8 = -0.0 and keeps the sign -- a dual-run
                    # (debug-log) parity break. Leaving the instruction in place lets
                    # the real runtime fold it, preserving -0.0. The lattice value is
                    # still -0.0, so consumers that fold to a non-(-0.0) result are
                    # unaffected.
                    continue
                const_override[i] = cv
        changed = (len(order) < nb) or (len(const_override) > 0)
        for e in range(ne):
            if self.reached[f.edges[e].src] and not <bint>keep_edge[e]:
                changed = True
        # Per-block surviving-edge spec, with const-fold / switch-prune rewrites.
        out_spec = {}
        for b in order:
            bi = <int32_t>b
            es = f.blocks[bi].edge_start
            ec = f.blocks[bi].edge_count
            survivors = [e for e in range(es, es + ec) if <bint>keep_edge[e]]
            tv = f.blocks[bi].test_val
            kind = <int32_t>self.lk[tv] if tv >= 0 else -1
            spec = []
            if kind == _LAT_CONST:
                for e in survivors:
                    spec.append((f.edges[e].dst, EDGE_COND_NONE, 0.0, 0, e))
                    if f.edges[e].cond_kind != EDGE_COND_NONE:
                        changed = True
            elif kind == _LAT_SET:
                has_none = False
                orig_has_none = False
                for e in range(es, es + ec):
                    if f.edges[e].cond_kind == EDGE_COND_NONE:
                        orig_has_none = True
                for e in survivors:
                    if f.edges[e].cond_kind == EDGE_COND_NONE:
                        has_none = True
                    spec.append((f.edges[e].dst, f.edges[e].cond_kind, f.edges[e].cond,
                                 f.edges[e].cond_is_int, e))
                # Promote the max-cond survivor to the default edge (dropping its
                # case comparison) ONLY when the exit/default path is provably dead,
                # i.e. every possible test value maps to a surviving case. This holds
                # in exactly two situations:
                #   (a) the block originally had a default edge that SCCP pruned --
                #       an executable default is only marked when some set element
                #       matches no case, so a pruned default means every element
                #       matched; or
                #   (b) every element of the lattice set equals some surviving value
                #       cond (checked below, C == so -0.0 matches 0.0; a NaN element
                #       matches nothing and correctly blocks the promotion).
                # For a DEFAULT-LESS block whose set has an element matching no case,
                # that element must fall through to exit (default-less semantics), so
                # the value edges are kept as-is -- promoting one to the default here
                # would wrongly route the missed element to that target.
                if not has_none and len(spec) > 0:
                    exhaustive = orig_has_none
                    if not exhaustive:
                        exhaustive = True
                        for bits in <object>self.ls[tv]:
                            cv = _bits_to_d(<uint64_t><object>bits)
                            matched = False
                            for si in range(len(spec)):
                                if spec[si][1] == EDGE_COND_VALUE and <double>spec[si][2] == cv:
                                    matched = True
                                    break
                            if not matched:
                                exhaustive = False
                                break
                    if exhaustive:
                        mi = -1
                        mc = None
                        for si in range(len(spec)):
                            if spec[si][1] == EDGE_COND_VALUE and (mc is None or spec[si][2] > mc):
                                mc = spec[si][2]
                                mi = si
                        if mi >= 0:
                            old = spec[mi]
                            spec[mi] = (old[0], EDGE_COND_NONE, 0.0, 0, old[4])
                            changed = True
            else:
                for e in survivors:
                    spec.append((f.edges[e].dst, f.edges[e].cond_kind, f.edges[e].cond,
                                 f.edges[e].cond_is_int, e))
            out_spec[bi] = spec
        return order, keep_instr, const_override, out_spec, changed


# --------------------------------------------------------------------------
# Shared arena rebuilder: emit a fresh compacted SSA Func from a kept-block RPO
# order, per-instr keep mask, const overrides, and per-block surviving-edge spec
# (5-tuples ``(dst_old, cond_kind, cond, cond_is_int, old_edge)``). Realigns phi
# operands to the surviving incoming edges in the new global-edge-index order.
# --------------------------------------------------------------------------

cdef int32_t _remap_place_c(
    Func dst, Func src, int32_t old_pid, dict newidx, dict place_map, dict const_override
) except -1:
    cdef int32_t kind = src.places[old_pid].kind
    cdef int32_t flags = src.places[old_pid].flags
    cdef int32_t br = src.places[old_pid].block_ref
    cdef int32_t iv = src.places[old_pid].index_val
    cdef int32_t off = src.places[old_pid].offset
    cdef bint baked
    if iv >= 0:
        # Normalize a constant index into the offset here, where the rebuild interns the place, so
        # the passes that follow see the address marshal-in would have built from the same CFG:
        # GVN keys a load on (block, index, offset) and LICM speculates only a constant-address
        # read, and emission would otherwise ship ``Add(index, offset)`` where a re-marshal of the
        # exported CFG ships the plain sum. Every place kind, because marshal-in bakes for every
        # kind and the offset semantics are kind-independent (ir.pxd): a real block, a pointer
        # target, and a temp all address ``value(index) + offset``. The index may be one this
        # rebuild is itself folding, so the override wins over what the source arena still says.
        override = const_override.get(iv)
        if override is None:
            baked = _bake_const_index(src, &off, &iv)
        else:
            baked = _bake_index_value(<double>override, &off, &iv)
        if baked and kind == PLACE_REAL_BLOCK:
            # Flag re-derivation stays real-block-only: only there is there a member to resolve, and
            # PLACE_RUNTIME_CONST is the only bit a baked index can turn on.
            flags = src._baked_index_flags(br, flags)
    if kind == PLACE_DYNAMIC_BLOCK:
        br = <int32_t>newidx[br]
    if iv >= 0:
        iv = <int32_t>newidx[iv]
    key = (kind, flags, br, iv, off)
    cached = place_map.get(key)
    if cached is not None:
        return <int32_t>cached
    cdef int32_t pid = _add_place(dst, <uint8_t>kind, <uint8_t>flags, br, iv, off)
    place_map[key] = pid
    return pid


def _build_compacted(Func src, list order, list keep_instr, dict const_override, dict out_spec):
    cdef Func dst = Func()
    cdef int32_t nb_old = src.n_blocks
    cdef int32_t nb_new = len(order)
    cdef int32_t i, b, bi, k, e, kk

    newblk = [-1] * nb_old
    for k in range(nb_new):
        newblk[<int32_t>order[k]] = k

    # consts / temps carry over 1:1 (ids preserved); override consts interned on top.
    if src.n_consts > 0:
        dst.consts = <double*>malloc(<size_t>src.n_consts * sizeof(double))
        if dst.consts == NULL:
            raise MemoryError()
        memcpy(dst.consts, src.consts, <size_t>src.n_consts * sizeof(double))
    dst.n_consts = src.n_consts
    dst.cap_consts = src.n_consts
    dst._rebuild_const_intern()
    if src.n_temps > 0:
        dst.temps = <TempInfo*>malloc(<size_t>src.n_temps * sizeof(TempInfo))
        if dst.temps == NULL:
            raise MemoryError()
        memcpy(dst.temps, src.temps, <size_t>src.n_temps * sizeof(TempInfo))
    dst.n_temps = src.n_temps
    dst.cap_temps = src.n_temps
    dst.names = list(src.names)
    dst._temp_intern = dict(src._temp_intern)
    dst._block_enum_by_id = dict(src._block_enum_by_id)
    dst.blocks_type = src.blocks_type
    dst.callback = src.callback
    dst._block_map = dict(src._block_map)
    dst.is_ssa = True

    override_cinfo = {}
    cdef double val
    cdef bint is_int
    cdef int32_t cid
    for i, oval in const_override.items():
        val = <double>oval
        cid = dst._intern_const(val)
        is_int = (not isinf(val)) and (not isnan(val)) and (val == floor(val))
        override_cinfo[i] = (cid, is_int)

    # phi operand maps keyed by old incoming edge.
    src_incoming = [[] for _ in range(nb_old)]
    for e in range(src.n_edges):
        src_incoming[src.edges[e].dst].append(e)
    phi_opmap = {}
    cdef int32_t pstart, pcount, p, astart
    for b in order:
        bi = <int32_t>b
        pstart = src.blocks[bi].phi_start
        pcount = src.blocks[bi].phi_count
        inclist = <list>src_incoming[bi]
        for p in range(pstart, pstart + pcount):
            astart = src.instrs[p].arg_start
            m = {}
            for k in range(src.instrs[p].nargs):
                m[<int32_t>inclist[k]] = <int32_t>src.args[astart + k]
            phi_opmap[p] = m

    # Emit new edges block-by-block; build per-old-block incoming (new order).
    new_edges = []
    incoming_new = [[] for _ in range(nb_old)]
    block_edge_start = [0] * nb_new
    block_edge_count = [0] * nb_new
    for k in range(nb_new):
        b = <int32_t>order[k]
        block_edge_start[k] = len(new_edges)
        for spec in out_spec.get(b, []):
            dst_old = <int32_t>spec[0]
            nei = len(new_edges)
            new_edges.append((k, newblk[dst_old], spec[1], spec[2], spec[3]))
            (<list>incoming_new[dst_old]).append((nei, spec[4]))
        block_edge_count[k] = len(new_edges) - block_edge_start[k]

    # Assign new instr ids + count args.
    newidx = {}
    block_instrs = [[] for _ in range(nb_new)]
    block_start = [0] * nb_new
    cdef int32_t next_idx = 0
    cdef int32_t total_args = 0
    cdef int32_t istart, icount, op
    for k in range(nb_new):
        b = <int32_t>order[k]
        block_start[k] = next_idx
        istart = src.blocks[b].instr_start
        icount = src.blocks[b].instr_count
        for i in range(istart, istart + icount):
            if not <bint>keep_instr[i]:
                continue
            (<list>block_instrs[k]).append(i)
            newidx[i] = next_idx
            next_idx += 1
            op = src.instrs[i].op
            if i in const_override:
                pass
            elif op == OPX_PHI:
                total_args += len(<list>incoming_new[b])
            elif op == OPX_CONST or op == OPX_UNDEF:
                pass
            else:
                total_args += src.instrs[i].nargs
    cdef int32_t total_instrs = next_idx

    dst.instrs = <Instr*>malloc(<size_t>(total_instrs if total_instrs > 0 else 1) * sizeof(Instr))
    dst.args = <uint32_t*>malloc(<size_t>(total_args if total_args > 0 else 1) * sizeof(uint32_t))
    if dst.instrs == NULL or dst.args == NULL:
        raise MemoryError()
    dst.n_instrs = total_instrs
    dst.cap_instrs = total_instrs
    dst.cap_args = total_args

    dst.blocks = <BlockInfo*>malloc(<size_t>(nb_new if nb_new > 0 else 1) * sizeof(BlockInfo))
    if dst.blocks == NULL:
        raise MemoryError()
    dst.n_blocks = nb_new
    dst.cap_blocks = nb_new
    dst.entry_block = newblk[src.entry_block]

    place_map = {}
    cdef int32_t arg_cursor = 0
    cdef int32_t ni, oldv, phi_first, phi_cnt, cnt, nn, val_new, pid, old_edge, operand
    cdef bint has_value_edge
    for k in range(nb_new):
        b = <int32_t>order[k]
        phi_first = -1
        phi_cnt = 0
        for oldv in <list>block_instrs[k]:
            ni = <int32_t>newidx[oldv]
            op = src.instrs[oldv].op
            dst.instrs[ni].block = k
            dst.instrs[ni].arg_start = arg_cursor
            if oldv in const_override:
                cid = <int32_t>override_cinfo[oldv][0]
                is_int = <bint>override_cinfo[oldv][1]
                dst.instrs[ni].op = OPX_CONST
                dst.instrs[ni].flags = <uint8_t>(FLAG_PURE | (FLAG_CONST_IS_INT if is_int else 0))
                dst.instrs[ni].aux = cid
                dst.instrs[ni].nargs = 0
            elif op == OPX_PHI:
                if phi_first == -1:
                    phi_first = ni
                phi_cnt += 1
                m = <dict>phi_opmap[oldv]
                cnt = 0
                for pair in <list>incoming_new[b]:
                    old_edge = <int32_t>pair[1]
                    operand = <int32_t>m[old_edge]
                    dst.args[arg_cursor] = <uint32_t><int32_t>newidx[operand]
                    arg_cursor += 1
                    cnt += 1
                dst.instrs[ni].op = OPX_PHI
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = src.instrs[oldv].aux
                dst.instrs[ni].nargs = <int16_t>cnt
            elif op == OPX_CONST:
                dst.instrs[ni].op = OPX_CONST
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = src.instrs[oldv].aux
                dst.instrs[ni].nargs = 0
            elif op == OPX_UNDEF:
                dst.instrs[ni].op = OPX_UNDEF
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = -1
                dst.instrs[ni].nargs = 0
            elif op == OPX_GET:
                pid = _remap_place_c(dst, src, src.instrs[oldv].aux, newidx, place_map, const_override)
                dst.instrs[ni].op = OPX_GET
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = pid
                dst.instrs[ni].nargs = 0
            elif op == OPX_SET:
                val_new = <int32_t>newidx[<int32_t>src.args[src.instrs[oldv].arg_start]]
                pid = _remap_place_c(dst, src, src.instrs[oldv].aux, newidx, place_map, const_override)
                dst.args[arg_cursor] = <uint32_t>val_new
                arg_cursor += 1
                dst.instrs[ni].op = OPX_SET
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = pid
                dst.instrs[ni].nargs = 1
            else:
                astart = src.instrs[oldv].arg_start
                nn = src.instrs[oldv].nargs
                for kk in range(nn):
                    dst.args[arg_cursor] = <uint32_t><int32_t>newidx[<int32_t>src.args[astart + kk]]
                    arg_cursor += 1
                dst.instrs[ni].op = <uint16_t>op
                dst.instrs[ni].flags = src.instrs[oldv].flags
                dst.instrs[ni].aux = src.instrs[oldv].aux
                dst.instrs[ni].nargs = <int16_t>nn
        dst.blocks[k].instr_start = <int32_t>block_start[k]
        dst.blocks[k].instr_count = len(<list>block_instrs[k])
        dst.blocks[k].phi_start = phi_first if phi_cnt > 0 else <int32_t>block_start[k]
        dst.blocks[k].phi_count = phi_cnt
        dst.blocks[k].rpo = k
        dst.blocks[k].idom = -1
        dst.blocks[k].edge_start = <int32_t>block_edge_start[k]
        dst.blocks[k].edge_count = <int32_t>block_edge_count[k]
        has_value_edge = False
        for spec in out_spec.get(b, []):
            if spec[1] == EDGE_COND_VALUE:
                has_value_edge = True
                break
        if has_value_edge and src.blocks[b].test_val >= 0:
            dst.blocks[k].test_val = <int32_t>newidx[src.blocks[b].test_val]
        else:
            dst.blocks[k].test_val = -1
    dst.n_args = arg_cursor

    # Edges array.
    cdef int32_t nen = len(new_edges)
    dst.edges = <Edge*>malloc(<size_t>(nen if nen > 0 else 1) * sizeof(Edge))
    if dst.edges == NULL:
        raise MemoryError()
    for e in range(nen):
        ne_t = new_edges[e]
        dst.edges[e].src = <int32_t>ne_t[0]
        dst.edges[e].dst = <int32_t>ne_t[1]
        dst.edges[e].cond_kind = <uint8_t>ne_t[2]
        dst.edges[e].cond = <double>ne_t[3]
        dst.edges[e].cond_is_int = <uint8_t>ne_t[4]
    dst.n_edges = nen
    dst.cap_edges = nen

    if src.undef_val >= 0 and <bint>keep_instr[src.undef_val]:
        dst.undef_val = <int32_t>newidx[src.undef_val]
    else:
        dst.undef_val = -1
    widened = set()
    if src._ssa_undef:
        for wv in src._ssa_undef:
            if <bint>keep_instr[wv]:
                widened.add(<int32_t>newidx[wv])
    dst._ssa_undef = widened

    return dst


# --------------------------------------------------------------------------
# GVN -- dominator-scoped hash value numbering + algebraic identities.
# Rewrites operands in place (uses -> dominating canonical value); the redundant
# defs become unused and DCE reclaims them.
# --------------------------------------------------------------------------

cdef int32_t _resolve(dict subst, int32_t v):
    while v in subst:
        v = <int32_t>subst[v]
    return v


cdef bint _is_c(Func f, int32_t v, double c):
    return f.instrs[v].op == OPX_CONST and f.consts[f.instrs[v].aux] == c


cdef bint _is_positive_zero(Func f, int32_t v):
    return _is_c(f, v, 0.0) and not signbit(f.consts[f.instrs[v].aux])


cdef int32_t _gvn_pair_args(Func f, int32_t left, int32_t right) except -1:
    cdef int32_t start = f.n_args
    cdef int64_t capacity
    cdef uint32_t* grown
    if start > 2147483645:
        raise OverflowError("instruction operand arena exceeds the int32 index limit")
    if start + 2 > f.cap_args:
        capacity = max(<int64_t>f.cap_args * 2, start + 2)
        capacity = min(capacity, <int64_t>2147483647)
        grown = <uint32_t*>realloc(f.args, <size_t>capacity * sizeof(uint32_t))
        if grown == NULL:
            raise MemoryError()
        f.args = grown
        f.cap_args = <int32_t>capacity
    f.args[start] = <uint32_t>left
    f.args[start + 1] = <uint32_t>right
    f.n_args += 2
    return start


def _gvn_instr(Func f, int32_t i, dict avail, list undo, dict subst, list is_bool, object widened, list changed):
    cdef int32_t op = f.instrs[i].op
    cdef int32_t astart = f.instrs[i].arg_start
    cdef int32_t n = f.instrs[i].nargs
    cdef int32_t pid, iv, ivr, inner, k, av, innerarg, neg_inner
    if i in widened:
        return
    if op == OPX_UNDEF or op == OPX_SET or op == OPX_PHI:
        return
    if op == OPX_CONST:
        key = ("c", f.instrs[i].aux)
        prev = avail.get(key)
        if prev is not None:
            subst[i] = <int32_t>prev
            changed[0] = True
            return
        undo.append(key)
        avail[key] = i
        return
    if op == OPX_GET:
        pid = f.instrs[i].aux
        if f.places[pid].kind == PLACE_REAL_BLOCK and not (f.places[pid].flags & PLACE_WRITABLE):
            iv = f.places[pid].index_val
            if iv >= 0:
                ivr = _resolve(subst, iv)
                if ivr in widened:
                    return
            else:
                ivr = -1
            key = ("g", f.places[pid].block_ref, ivr, f.places[pid].offset)
            prev = avail.get(key)
            if prev is not None:
                subst[i] = <int32_t>prev
                changed[0] = True
                return
            undo.append(key)
            avail[key] = i
        return
    if not (f.instrs[i].flags & FLAG_PURE):
        return
    # resolve operands (skip GVN if any operand is a dominance-relaxed UNDEF value).
    a = []
    for k in range(n):
        av = _resolve(subst, <int32_t>f.args[astart + k])
        if av in widened:
            return
        a.append(av)
    if op == OP_If and n == 3:
        if _is_positive_zero(f, <int32_t>a[1]) and _is_c(f, <int32_t>a[2], 1.0):
            op = OP_Not
            n = 1
            a = [a[0]]
        elif _is_c(f, <int32_t>a[1], 1.0) and _is_positive_zero(f, <int32_t>a[2]):
            if <bint>is_bool[<int32_t>a[0]]:
                subst[i] = <int32_t>a[0]
                changed[0] = True
                return
            op = OP_NotEqual
            n = 2
            a = [a[0], a[2]]
        if op != OP_If:
            f.instrs[i].op = <uint16_t>op
            f.instrs[i].nargs = <int16_t>n
            changed[0] = True
    # algebraic identities (binary/unary forms).
    if op == OP_Add and n == 2:
        if _is_c(f, <int32_t>a[1], 0.0):
            subst[i] = <int32_t>a[0]; changed[0] = True; return
        if _is_c(f, <int32_t>a[0], 0.0):
            subst[i] = <int32_t>a[1]; changed[0] = True; return
        if f.instrs[<int32_t>a[1]].op == OP_Negate and f.instrs[<int32_t>a[1]].nargs == 1:
            # x + (-y) -> x - y  (bit-exact IEEE: a + (-y) == a - y). Only the
            # trailing arg (args[1]); the Add spine's FP order is preserved.
            neg_inner = _resolve(subst, <int32_t>f.args[f.instrs[<int32_t>a[1]].arg_start])
            f.instrs[i].op = OP_Subtract
            f.args[astart + 1] = <uint32_t>neg_inner
            op = OP_Subtract
            a[1] = neg_inner
            changed[0] = True
    elif op == OP_Subtract and n == 2:
        if _is_c(f, <int32_t>a[1], 0.0):
            subst[i] = <int32_t>a[0]; changed[0] = True; return
        if _is_c(f, <int32_t>a[0], 0.0):
            # 0 - x -> Negate(x)  (deliberate -0.0 tolerance: 0 - 0.0 == +0.0 but
            # Negate(0.0) == -0.0)
            f.instrs[i].op = OP_Negate
            f.args[astart] = <uint32_t><int32_t>a[1]
            f.instrs[i].nargs = 1
            op = OP_Negate
            n = 1
            a = [a[1]]
            changed[0] = True
        elif f.instrs[<int32_t>a[1]].op == OP_Negate and f.instrs[<int32_t>a[1]].nargs == 1:
            # x - (-y) -> x + y  (bit-exact IEEE: a - (-y) == a + y).
            neg_inner = _resolve(subst, <int32_t>f.args[f.instrs[<int32_t>a[1]].arg_start])
            f.instrs[i].op = OP_Add
            f.args[astart + 1] = <uint32_t>neg_inner
            op = OP_Add
            a[1] = neg_inner
            changed[0] = True
    elif op == OP_Multiply and n == 2:
        if _is_c(f, <int32_t>a[1], 1.0):
            subst[i] = <int32_t>a[0]; changed[0] = True; return
        if _is_c(f, <int32_t>a[0], 1.0):
            subst[i] = <int32_t>a[1]; changed[0] = True; return
    elif op == OP_Divide and n == 2:
        if _is_c(f, <int32_t>a[1], 1.0):
            subst[i] = <int32_t>a[0]; changed[0] = True; return
    if op == OP_Negate and n == 1:
        inner = <int32_t>a[0]
        if f.instrs[inner].op == OP_Negate:
            subst[i] = _resolve(subst, <int32_t>f.args[f.instrs[inner].arg_start])
            changed[0] = True
            return
    if op == OP_Not and n == 1:
        inner = <int32_t>a[0]
        if f.instrs[inner].op == OP_Not:
            innerarg = _resolve(subst, <int32_t>f.args[f.instrs[inner].arg_start])
            if <bint>is_bool[innerarg]:
                subst[i] = innerarg
                changed[0] = True
                return
    if (op == OP_Min or op == OP_Max) and n == 2 and a[0] == a[1]:
        subst[i] = <int32_t>a[0]; changed[0] = True; return
    # commutative canonicalization by value id (Equal/NotEqual/Max/Min only).
    if (op == OP_Equal or op == OP_NotEqual or op == OP_Max or op == OP_Min) and n == 2 and a[0] > a[1]:
        tmp = a[0]; a[0] = a[1]; a[1] = tmp
        changed[0] = True
    # persist resolved + canonical operands.
    for k in range(n):
        f.args[astart + k] = <uint32_t><int32_t>a[k]
    key = ("o", op, tuple(a))
    prev = avail.get(key)
    if prev is not None:
        subst[i] = <int32_t>prev
        changed[0] = True
        return
    undo.append(key)
    avail[key] = i


def _apply_subst(Func f, dict subst):
    cdef int32_t i, b, k, astart, nargs, tv, pid
    for i in range(f.n_instrs):
        astart = f.instrs[i].arg_start
        nargs = f.instrs[i].nargs
        for k in range(nargs):
            f.args[astart + k] = <uint32_t>_resolve(subst, <int32_t>f.args[astart + k])
    for b in range(f.n_blocks):
        tv = f.blocks[b].test_val
        if tv >= 0:
            f.blocks[b].test_val = _resolve(subst, tv)
    for pid in range(f.n_places):
        if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
            f.places[pid].block_ref = _resolve(subst, f.places[pid].block_ref)
        if f.places[pid].index_val >= 0:
            f.places[pid].index_val = _resolve(subst, f.places[pid].index_val)


def _collapse_trivial_phis(Func f):
    """Collapse single-operand phis (pure copies left by SCCP edge pruning).

    When SCCP prunes a block's dead incoming edges, its phis realign to the
    surviving edges; a phi reduced to one operand is just a copy of that operand
    (which, coming from the sole predecessor, dominates the block). Substitute it
    away in place; DCE then drops the now-unused phi. Chains (a 1-phi feeding a
    1-phi) resolve through the subst map.
    """
    cdef int32_t b, ps, pc, p, e, d, operand
    # A 1-operand phi has exactly one incoming edge. Record, per block, whether
    # that sole incoming edge is a self-edge (src == dst): such a phi's operand is
    # NOT guaranteed to dominate the block (it may be the phi itself -> a subst[p]=p
    # cycle that hangs _resolve, or a value defined later in the same block ->
    # def-before-use). Leave those degenerate phis for DCE/later rounds.
    cdef list in_count = [0] * f.n_blocks
    cdef list sole_in_src = [-1] * f.n_blocks
    for e in range(f.n_edges):
        d = f.edges[e].dst
        in_count[d] = <int32_t>in_count[d] + 1
        sole_in_src[d] = f.edges[e].src
    subst = {}
    for b in range(f.n_blocks):
        if <int32_t>in_count[b] == 1 and <int32_t>sole_in_src[b] == b:
            continue  # sole incoming edge is a self-edge: skip all 1-op phis here
        ps = f.blocks[b].phi_start
        pc = f.blocks[b].phi_count
        for p in range(ps, ps + pc):
            if f.instrs[p].nargs == 1:
                operand = <int32_t>f.args[f.instrs[p].arg_start]
                if operand == p:
                    continue  # self-referential single operand: not a copy
                subst[p] = operand
    if subst:
        _apply_subst(f, subst)
        return (f, True)
    return (f, False)


cdef bint _complement_comparisons(Func f, object widened):
    cdef list uses = None
    cdef int32_t i, inner, op, left, right
    cdef bint changed = False
    for i in range(f.n_instrs):
        if f.instrs[i].op != OP_Not or f.instrs[i].nargs != 1 or i in widened:
            continue
        inner = <int32_t>f.args[f.instrs[i].arg_start]
        op = f.instrs[inner].op
        if (op != OP_Equal and op != OP_NotEqual) or f.instrs[inner].nargs != 2 or inner in widened:
            continue
        if f.instrs[inner].block != f.instrs[i].block or not _no_effect_between(f, inner, i):
            continue
        left = <int32_t>f.args[f.instrs[inner].arg_start]
        right = <int32_t>f.args[f.instrs[inner].arg_start + 1]
        if left in widened or right in widened:
            continue
        if uses is None:
            uses = _value_uses(f)
        if <int32_t>uses[inner] > 1:
            continue
        f.instrs[i].arg_start = _gvn_pair_args(f, left, right)
        f.instrs[i].op = OP_NotEqual if op == OP_Equal else OP_Equal
        f.instrs[i].nargs = 2
        uses[inner] = <int32_t>uses[inner] - 1
        uses[left] = <int32_t>uses[left] + 1
        uses[right] = <int32_t>uses[right] + 1
        changed = True
    return changed


def _run_gvn_inplace(Func f):
    cdef Dominators D = compute_dominators(f)
    is_bool = _compute_bool(f)
    widened = f._ssa_undef if f._ssa_undef is not None else set()
    subst = {}
    avail = {}
    changed = [False]
    cdef int32_t entry = f.entry_block
    cdef int32_t b, i, istart, icount, ci, ch_start, ch_end
    work = [("enter", entry)]
    while work:
        frame = work.pop()
        if frame[0] == "exit":
            # Unwind this dominator scope: GVN inserts a key only when it was absent,
            # so every undo entry is a fresh insertion -- unwinding always deletes it.
            for key in <list>frame[1]:
                del avail[key]
            continue
        b = <int32_t>frame[1]
        undo = []
        istart = f.blocks[b].instr_start
        icount = f.blocks[b].instr_count
        for i in range(istart, istart + icount):
            if f.instrs[i].op == OPX_PHI:
                continue
            _gvn_instr(f, i, avail, undo, subst, is_bool, widened, changed)
        work.append(("exit", undo))
        ch_start = D.child_head[b]
        ch_end = D.child_head[b + 1]
        for ci in range(ch_end - 1, ch_start - 1, -1):
            work.append(("enter", D.child_list[ci]))
    if subst or <bint>changed[0]:
        _apply_subst(f, subst)
    # Later CSE can add users to an earlier comparison, so decide whether to
    # replace Not after all aliases are resolved.
    complemented = _complement_comparisons(f, widened)
    return (f, bool(subst) or <bint>changed[0] or complemented)


# --------------------------------------------------------------------------
# Two-way branch canonicalization: peel Not and comparisons against zero.
# Runs in the shared mid-end pass (fast + standard), after
# GVN's _apply_subst (so tests/operands are resolved) and before DCE (so a freed
# test expression is reaped). Pure edge relabel on the arena; no instrs move.
# --------------------------------------------------------------------------

cdef list _value_uses(Func f):
    cdef list uses = [0] * f.n_instrs
    cdef int32_t i, k, v, op, pid, b
    for i in range(f.n_instrs):
        if f.instrs[i].flags & FLAG_STMT_ROOT:
            uses[i] = <int32_t>uses[i] + 1
        for k in range(f.instrs[i].nargs):
            v = <int32_t>f.args[f.instrs[i].arg_start + k]
            uses[v] = <int32_t>uses[v] + 1
        op = f.instrs[i].op
        if op == OPX_GET or op == OPX_SET:
            pid = f.instrs[i].aux
            if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
                v = f.places[pid].block_ref
                uses[v] = <int32_t>uses[v] + 1
            v = f.places[pid].index_val
            if v >= 0:
                uses[v] = <int32_t>uses[v] + 1
    for b in range(f.n_blocks):
        v = f.blocks[b].test_val
        if v >= 0:
            uses[v] = <int32_t>uses[v] + 1
    return uses


def _canon_branch_not(Func f):
    """Normalize zero/nonzero tests on two-way ``{VALUE 0, NONE}`` blocks.

    Not and Equal against zero reverse edge polarity; NotEqual against zero
    preserves it. These identities include NaN, whose truthiness is nonzero.
    Relabel edges in place so incoming-edge indices keep their phi operands.
    Multiway tests compare exact values and cannot use this normalization.
    Keep shared comparisons: exposing their operand to another use can force
    materialization that costs more than the removed comparison.
    """
    cdef int32_t nb = f.n_blocks
    cdef Edge* edges = f.edges
    cdef int32_t b, e, estart, ecount, tv, original_tv, val_e, none_e, count, op, a0, a1, next_tv
    cdef bint changed = False
    cdef list uses = None
    cdef list peeled_not
    for b in range(nb):
        ecount = f.blocks[b].edge_count
        if ecount != 2:
            continue
        tv = f.blocks[b].test_val
        if tv < 0:
            continue
        estart = f.blocks[b].edge_start
        val_e = -1
        none_e = -1
        for e in range(estart, estart + ecount):
            if edges[e].cond_kind == EDGE_COND_NONE:
                none_e = e
            elif edges[e].cond_kind == EDGE_COND_VALUE and edges[e].cond == 0.0:
                val_e = e
        if val_e < 0 or none_e < 0:
            continue
        count = 0
        original_tv = tv
        peeled_not = []
        while True:
            op = f.instrs[tv].op
            if op == OP_Not and f.instrs[tv].nargs == 1:
                peeled_not.append(tv)
                tv = <int32_t>f.args[f.instrs[tv].arg_start]
                count += 1
            elif (op == OP_Equal or op == OP_NotEqual) and f.instrs[tv].nargs == 2:
                a0 = <int32_t>f.args[f.instrs[tv].arg_start]
                a1 = <int32_t>f.args[f.instrs[tv].arg_start + 1]
                if _is_c(f, a0, 0.0):
                    next_tv = a1
                elif _is_c(f, a1, 0.0):
                    next_tv = a0
                else:
                    break
                if uses is None:
                    uses = _value_uses(f)
                if <int32_t>uses[tv] > 1 or any(<int32_t>uses[v] > 1 for v in peeled_not):
                    break
                tv = next_tv
                if op == OP_Equal:
                    count += 1
            else:
                break
        if tv == original_tv:
            continue
        f.blocks[b].test_val = tv
        if count % 2 == 1:
            edges[val_e].cond_kind = EDGE_COND_NONE
            edges[val_e].cond = 0.0
            edges[val_e].cond_is_int = 0
            edges[none_e].cond_kind = EDGE_COND_VALUE
            edges[none_e].cond = 0.0
            edges[none_e].cond_is_int = 1
        changed = True
    return changed


# --------------------------------------------------------------------------
# DCE: mark observable values and their data and control dependencies. Potentially
# nonterminating cycles are observable too; only proven finite cycles may vanish.
# --------------------------------------------------------------------------


def _dce_rpo(list succ, int32_t entry):
    visited = [False] * len(succ)
    post = []
    stack = [(entry, 0)]
    visited[entry] = True
    cdef int32_t b, k, ch
    while stack:
        b, k = stack[len(stack) - 1]
        if k < len(<list>succ[b]):
            stack[len(stack) - 1] = (b, k + 1)
            ch = <int32_t>succ[b][k]
            if not <bint>visited[ch]:
                visited[ch] = True
                stack.append((ch, 0))
        else:
            post.append(b)
            stack.pop()
    post.reverse()
    return post


def _dce_finite_component(Func f, list component, list incoming, list succ):
    """Prove termination of a single-entry, unit-step counted cycle in f32."""
    cdef int32_t b, e, header, tv, op, phi, bound_v, a, k, v, update_op, operand, const_v, compared
    cdef int32_t body_dst = -1
    cdef int32_t exit_dst = -1
    cdef double bound, initial, step, delta
    members = set(component)
    headers = set()
    for b in component:
        for e in <list>incoming[b]:
            if f.edges[e].src not in members:
                headers.add(b)
    if len(headers) != 1:
        return False
    header = <int32_t>next(iter(headers))
    tv = f.blocks[header].test_val
    if tv < 0 or f.blocks[header].edge_count != 2:
        return False
    op = f.instrs[tv].op
    if op not in (OP_Less, OP_LessOr, OP_Greater, OP_GreaterOr) or f.instrs[tv].nargs != 2:
        return False
    phi = <int32_t>f.args[f.instrs[tv].arg_start]
    bound_v = <int32_t>f.args[f.instrs[tv].arg_start + 1]
    if f.instrs[phi].op == OPX_CONST:
        phi, bound_v = bound_v, phi
        if op == OP_Less:
            op = OP_Greater
        elif op == OP_LessOr:
            op = OP_GreaterOr
        elif op == OP_Greater:
            op = OP_Less
        else:
            op = OP_LessOr
    step = 1.0 if op == OP_Less or op == OP_LessOr else -1.0
    compared = phi
    # cfg_cleanup can rotate the header into its latch, comparing the updated
    # counter. The comparison and the backedge update must use the same unit step;
    # comparing i - 1 while incrementing i can remain true after f32 rounding stops i from increasing.
    update_op = f.instrs[compared].op
    if update_op in (OP_Add, OP_Subtract) and f.instrs[compared].nargs == 2:
        phi = <int32_t>f.args[f.instrs[compared].arg_start]
        const_v = <int32_t>f.args[f.instrs[compared].arg_start + 1]
        if update_op == OP_Add and f.instrs[phi].op == OPX_CONST:
            phi, const_v = const_v, phi
        if f.instrs[const_v].op != OPX_CONST:
            return False
        delta = f.consts[f.instrs[const_v].aux]
        if update_op == OP_Subtract:
            delta = -delta
        if delta != step:
            return False
    if (f.instrs[phi].op != OPX_PHI or f.instrs[phi].block != header
            or f.instrs[bound_v].op != OPX_CONST):
        return False
    for e in range(f.blocks[header].edge_start, f.blocks[header].edge_start + 2):
        if f.edges[e].cond_kind == EDGE_COND_VALUE and f.edges[e].cond == 0.0:
            exit_dst = f.edges[e].dst
        elif f.edges[e].cond_kind == EDGE_COND_NONE:
            body_dst = f.edges[e].dst
    if exit_dst < 0 or exit_dst in members or body_dst not in members:
        return False
    bound = f.consts[f.instrs[bound_v].aux]
    # Both the comparison and every unit update must stay in the f32 exact-integer
    # range. Leave room for the last update of an inclusive comparison.
    if not isfinite(bound) or not (-16777215.0 <= bound <= 16777215.0) or bound != floor(bound):
        return False
    for k in range(f.instrs[phi].nargs):
        e = <int32_t>incoming[header][k]
        v = <int32_t>f.args[f.instrs[phi].arg_start + k]
        if f.edges[e].src not in members:
            if f.instrs[v].op != OPX_CONST:
                return False
            initial = f.consts[f.instrs[v].aux]
            if (not isfinite(initial) or not (-16777215.0 <= initial <= 16777215.0)
                    or initial != floor(initial)):
                return False
        else:
            update_op = f.instrs[v].op
            if update_op not in (OP_Add, OP_Subtract) or f.instrs[v].nargs != 2:
                return False
            operand = <int32_t>f.args[f.instrs[v].arg_start]
            const_v = <int32_t>f.args[f.instrs[v].arg_start + 1]
            if update_op == OP_Add and const_v == phi:
                operand, const_v = const_v, operand
            if operand != phi or f.instrs[const_v].op != OPX_CONST:
                return False
            delta = f.consts[f.instrs[const_v].aux]
            if update_op == OP_Subtract:
                delta = -delta
            if delta != step:
                return False
    # Every cycle must return through the induction header. An inner cycle could
    # run forever without advancing this counter, even when its outer bound is finite.
    indegree = {b: 0 for b in component if b != header}
    for b in component:
        if b == header:
            continue
        for a in <list>succ[b]:
            if a in indegree:
                indegree[a] += 1
    queue = [b for b in component if b != header and indegree[b] == 0]
    k = 0
    while k < len(queue):
        b = <int32_t>queue[k]
        k += 1
        for a in <list>succ[b]:
            if a in indegree:
                indegree[a] -= 1
                if indegree[a] == 0:
                    queue.append(a)
    return len(queue) == len(indegree)


def _dce_control_info(Func f):
    cdef int32_t nb = f.n_blocks
    cdef int32_t b, e, a, cur, p, q, runner, stop
    succ = [[] for _ in range(nb + 1)]
    incoming = [[] for _ in range(nb)]
    pred = [[] for _ in range(nb + 1)]
    implicit_exit = [True] * nb
    for e in range(f.n_edges):
        b = f.edges[e].src
        a = f.edges[e].dst
        succ[b].append(a)
        pred[a].append(b)
        incoming[a].append(e)
        if f.edges[e].cond_kind == EDGE_COND_NONE:
            implicit_exit[b] = False

    # Arena blocks are already in forward RPO, the order needed for Kosaraju's reverse-graph traversal.
    seen = [False] * nb
    cycle_roots = []
    for b in range(nb):
        if <bint>seen[b]:
            continue
        component = []
        stack = [b]
        seen[b] = True
        while stack:
            cur = <int32_t>stack.pop()
            component.append(cur)
            for a in <list>pred[cur]:
                if not <bint>seen[a]:
                    seen[a] = True
                    stack.append(a)
        if len(component) > 1 or b in succ[b]:
            if not _dce_finite_component(f, component, incoming, succ):
                cycle_roots.extend(component)

    # For cycles whose termination is unknown, a virtual exit at every block accounts
    # for infinite paths when computing postdominance. Keeping these blocks live also
    # preserves entry into a cycle, including an irreducible one or one with no real exit.
    for b in cycle_roots:
        implicit_exit[b] = True
    for b in range(nb):
        if <bint>implicit_exit[b]:
            succ[b].append(nb)
            pred[nb].append(b)
    reverse_rpo = _dce_rpo(pred, nb)
    rank = [-1] * (nb + 1)
    for b in range(len(reverse_rpo)):
        rank[<int32_t>reverse_rpo[b]] = b
    postdom = [-1] * (nb + 1)
    postdom[nb] = nb
    changed = True
    while changed:
        changed = False
        for b in reverse_rpo:
            if b == nb:
                continue
            p = -1
            for a in <list>succ[b]:
                if <int32_t>postdom[a] < 0:
                    continue
                if p < 0:
                    p = a
                    continue
                q = a
                while p != q:
                    while <int32_t>rank[p] > <int32_t>rank[q]:
                        p = <int32_t>postdom[p]
                    while <int32_t>rank[q] > <int32_t>rank[p]:
                        q = <int32_t>postdom[q]
            if p >= 0 and p != <int32_t>postdom[b]:
                postdom[b] = p
                changed = True
    control = [[] for _ in range(nb)]
    for b in range(nb):
        stop = <int32_t>postdom[b]
        for a in <list>succ[b]:
            runner = a
            while runner != stop and runner != nb:
                control[runner].append(b)
                runner = <int32_t>postdom[runner]
    return control, cycle_roots, rank, incoming


def _run_dce(Func f):
    cdef int32_t n = f.n_instrs
    cdef int32_t nb = f.n_blocks
    live = [False] * n
    live_block = [False] * nb
    live_branch = [False] * nb
    wl = []
    block_wl = []
    cdef int32_t i, b, tv, op, astart, nargs, k, a, pid, br, ivv, v, e, es, ec, selected, best
    control, cycle_roots, rank, incoming = _dce_control_info(f)
    for b in cycle_roots:
        live_block[b] = True
        block_wl.append(b)
        live_branch[b] = True
        tv = f.blocks[b].test_val
        if tv >= 0 and not <bint>live[tv]:
            live[tv] = True
            wl.append(tv)
    for i in range(n):
        # A side-effecting value can lack FLAG_STMT_ROOT after its scalar store was
        # promoted to SSA. Random has no side-effect flag and remains removable when unused.
        if f.instrs[i].flags & (FLAG_STMT_ROOT | FLAG_SIDE_EFFECT):
            if not <bint>live[i]:
                live[i] = True
                wl.append(i)
    while wl or block_wl:
        while block_wl:
            b = <int32_t>block_wl.pop()
            for a in <list>control[b]:
                if not <bint>live_branch[a]:
                    live_branch[a] = True
                    if not <bint>live_block[a]:
                        live_block[a] = True
                        block_wl.append(a)
                    tv = f.blocks[a].test_val
                    if tv >= 0 and not <bint>live[tv]:
                        live[tv] = True
                        wl.append(tv)
        if not wl:
            continue
        v = <int32_t>wl.pop()
        b = f.instrs[v].block
        if not <bint>live_block[b]:
            live_block[b] = True
            block_wl.append(b)
        op = f.instrs[v].op
        if op == OPX_CONST or op == OPX_UNDEF:
            continue
        astart = f.instrs[v].arg_start
        nargs = f.instrs[v].nargs
        if op == OPX_PHI:
            # A live phi observes which incoming edge ran, even if its operands
            # were all defined before the branch and have no control dependencies.
            for e in <list>incoming[b]:
                a = f.edges[e].src
                if not <bint>live_block[a]:
                    live_block[a] = True
                    block_wl.append(a)
                live_branch[a] = True
                tv = f.blocks[a].test_val
                if tv >= 0 and not <bint>live[tv]:
                    live[tv] = True
                    wl.append(tv)
        for k in range(nargs):
            a = <int32_t>f.args[astart + k]
            if not <bint>live[a]:
                live[a] = True
                wl.append(a)
        if op == OPX_GET or op == OPX_SET:
            pid = f.instrs[v].aux
            if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
                br = f.places[pid].block_ref
                if not <bint>live[br]:
                    live[br] = True
                    wl.append(br)
            ivv = f.places[pid].index_val
            if ivv >= 0 and not <bint>live[ivv]:
                live[ivv] = True
                wl.append(ivv)
    changed = False
    out_spec = {}
    succ = [[] for _ in range(nb)]
    for b in range(nb):
        es = f.blocks[b].edge_start
        ec = f.blocks[b].edge_count
        spec = []
        if not <bint>live_branch[b] and f.blocks[b].test_val >= 0:
            # Choose an existing edge toward the virtual exit. Decreasing the rank
            # in the reversed graph's RPO prevents a dead finite cycle from becoming infinite.
            selected = -1
            best = nb + 1
            has_default = False
            for e in range(es, es + ec):
                if f.edges[e].cond_kind == EDGE_COND_NONE:
                    has_default = True
                a = f.edges[e].dst
                if <int32_t>rank[a] < best:
                    best = <int32_t>rank[a]
                    selected = e
            if has_default and selected >= 0:
                spec.append((f.edges[selected].dst, EDGE_COND_NONE, 0.0, 0, selected))
            changed = True
        else:
            for e in range(es, es + ec):
                spec.append((f.edges[e].dst, f.edges[e].cond_kind, f.edges[e].cond, f.edges[e].cond_is_int, e))
        out_spec[b] = spec
        succ[b] = [item[0] for item in spec]
    order = _dce_rpo(succ, f.entry_block)
    reachable = set(order)
    for i in range(n):
        if f.instrs[i].block not in reachable:
            live[i] = False
        if not <bint>live[i]:
            changed = True
    if not changed:
        return (f, False)
    newf = _build_compacted(f, order, live, {}, out_spec)
    return (newf, True)


# ==========================================================================
# LICM and rewrite_switch -- standard-level SSA passes.
#
# Both reshape the CFG on SSA form (phis live). ``rewrite_switch`` rewrites block
# tests + edge conds/targets, drops dead blocks, and relocates escaping consts to
# entry; LICM relocates instructions into a fresh preheader block. Both rebuild
# through the general model-driven rebuilder ``_emit_from_model`` below.
# ==========================================================================


# ---- general model-driven SSA arena rebuilder ----------------------------
# A "model" is a list of plan-blocks (``pblocks``; arbitrary order, entry given).
# Each plan-block is a dict:
#   "items": value items in schedule order (phis first):
#       ("i",  old_vid, opmap|None)   copy src instr old_vid. If it is an OPX_PHI,
#                                     ``opmap`` {edge_key: vref} gives per-edge
#                                     operands; otherwise opmap is None (operands
#                                     copied from src and remapped).
#       ("np", token, temp_id, opmap) a brand-new phi ({edge_key: vref}).
#   "test":  vref | None
#   "edges": list of [dst_pb, cond_kind, cond, cond_is_int, edge_key]
# vref = ("o", old_vid) | ("n", token). ``edge_key`` is any hashable, matched
# between an incoming edge spec and a phi's opmap. Produces a fresh SSA ``Func``.

cdef inline int32_t _model_dense_get(list mapping, int32_t old) except -1:
    cdef int32_t new
    if old < 0 or old >= len(mapping):
        raise KeyError(old)
    new = <int32_t>mapping[old]
    if new < 0:
        raise KeyError(old)
    return new


cdef inline int32_t _model_dense_index(list mapping, int32_t index) except -1:
    if index < 0 or index >= len(mapping):
        raise KeyError(index)
    return index


cdef inline void _model_dense_set(list mapping, int32_t old, int32_t new) except *:
    mapping[_model_dense_index(mapping, old)] = new


cdef int32_t _resolve_vref(object ref, list oldmap, dict tokenmap) except -1:
    if <str>ref[0] == "o":
        return _model_dense_get(oldmap, <int32_t>ref[1])
    return <int32_t>tokenmap[ref[1]]


cdef int32_t _remap_place_model(
    Func dst, Func src, int32_t old_pid, list oldmap, dict place_map
) except -1:
    cdef int32_t kind = src.places[old_pid].kind
    cdef int32_t flags = src.places[old_pid].flags
    cdef int32_t br = src.places[old_pid].block_ref
    cdef int32_t iv = src.places[old_pid].index_val
    cdef int32_t off = src.places[old_pid].offset
    cdef bint baked
    if iv >= 0:
        baked = _bake_const_index(src, &off, &iv)
        if baked and kind == PLACE_REAL_BLOCK:
            flags = src._baked_index_flags(br, flags)
    if kind == PLACE_DYNAMIC_BLOCK:
        br = _model_dense_get(oldmap, br)
    if iv >= 0:
        iv = _model_dense_get(oldmap, iv)
    key = (kind, flags, br, iv, off)
    cached = place_map.get(key)
    if cached is not None:
        return <int32_t>cached
    cdef int32_t pid = _add_place(dst, <uint8_t>kind, <uint8_t>flags, br, iv, off)
    place_map[key] = pid
    return pid


def _emit_from_model(Func src, list pblocks, int entry_pb):
    cdef Func dst = Func()
    cdef int32_t npb = len(pblocks)
    cdef int32_t i, k, pb, kk, nn, astart, ov, op, pid, val_new, ni, arg_cursor
    cdef int32_t total_instrs, total_args, nb_new, ninc

    # --- reachability + RPO from entry over model edges ---
    visited = [False] * npb
    post = []
    _model_dense_index(visited, entry_pb)
    stack = [(entry_pb, 0)]
    visited[entry_pb] = True
    while stack:
        top = stack[len(stack) - 1]
        node = <int32_t>top[0]
        idx = <int32_t>top[1]
        slist = <list>(<dict>pblocks[node])["edges"]
        if idx < len(slist):
            stack[len(stack) - 1] = (node, idx + 1)
            ch = <int32_t>(<list>slist[idx])[0]
            _model_dense_index(visited, ch)
            if not <bint>visited[ch]:
                visited[ch] = True
                stack.append((ch, 0))
        else:
            post.append(node)
            stack.pop()
    rpo = list(reversed(post))
    nb_new = len(rpo)
    new_bid = [-1] * npb
    for k in range(nb_new):
        new_bid[<int32_t>rpo[k]] = k

    # --- consts / temps / names carry over 1:1 (ids preserved) ---
    if src.n_consts > 0:
        dst.consts = <double*>malloc(<size_t>src.n_consts * sizeof(double))
        if dst.consts == NULL:
            raise MemoryError()
        memcpy(dst.consts, src.consts, <size_t>src.n_consts * sizeof(double))
    dst.n_consts = src.n_consts
    dst.cap_consts = src.n_consts
    dst._rebuild_const_intern()
    if src.n_temps > 0:
        dst.temps = <TempInfo*>malloc(<size_t>src.n_temps * sizeof(TempInfo))
        if dst.temps == NULL:
            raise MemoryError()
        memcpy(dst.temps, src.temps, <size_t>src.n_temps * sizeof(TempInfo))
    dst.n_temps = src.n_temps
    dst.cap_temps = src.n_temps
    dst.names = list(src.names)
    dst._temp_intern = dict(src._temp_intern)
    dst._block_enum_by_id = dict(src._block_enum_by_id)
    dst.blocks_type = src.blocks_type
    dst.callback = src.callback
    dst._block_map = dict(src._block_map)
    dst.is_ssa = True

    # --- edges (block-by-block in RPO) + per-dst incoming (new-edge-index order) ---
    new_edges = []
    incoming_new = [[] for _ in range(nb_new)]
    block_edge_start = [0] * nb_new
    block_edge_count = [0] * nb_new
    for k in range(nb_new):
        pb = <int32_t>rpo[k]
        block_edge_start[k] = len(new_edges)
        for espec in <list>(<dict>pblocks[pb])["edges"]:
            dst_pb = <int32_t>espec[0]
            nb_dst = _model_dense_get(new_bid, dst_pb)
            nei = len(new_edges)
            new_edges.append((k, nb_dst, <int32_t>espec[1], <double>espec[2], <int32_t>espec[3]))
            (<list>incoming_new[nb_dst]).append((nei, espec[4]))
        block_edge_count[k] = len(new_edges) - block_edge_start[k]

    # --- assign new value ids (phis first per block already, by item order) ---
    oldmap = [-1] * src.n_instrs
    tokenmap = {}
    block_items = [None] * nb_new
    block_start = [0] * nb_new
    ni = 0
    for k in range(nb_new):
        pb = <int32_t>rpo[k]
        items = <list>(<dict>pblocks[pb])["items"]
        block_items[k] = items
        block_start[k] = ni
        for it in items:
            if <str>it[0] == "i":
                _model_dense_set(oldmap, <int32_t>it[1], ni)
            else:
                tokenmap[it[1]] = ni
            ni += 1
    total_instrs = ni

    # --- count operand slots ---
    total_args = 0
    for k in range(nb_new):
        ninc = len(<list>incoming_new[k])
        for it in <list>block_items[k]:
            if <str>it[0] == "np":
                total_args += ninc
            else:
                ov = <int32_t>it[1]
                op = src.instrs[ov].op
                if op == OPX_PHI:
                    total_args += ninc
                elif op == OPX_CONST or op == OPX_UNDEF or op == OPX_GET:
                    pass
                elif op == OPX_SET:
                    total_args += 1
                else:
                    total_args += src.instrs[ov].nargs

    dst.instrs = <Instr*>malloc(<size_t>(total_instrs if total_instrs > 0 else 1) * sizeof(Instr))
    dst.args = <uint32_t*>malloc(<size_t>(total_args if total_args > 0 else 1) * sizeof(uint32_t))
    if dst.instrs == NULL or dst.args == NULL:
        raise MemoryError()
    dst.n_instrs = total_instrs
    dst.cap_instrs = total_instrs
    dst.cap_args = total_args

    dst.blocks = <BlockInfo*>malloc(<size_t>(nb_new if nb_new > 0 else 1) * sizeof(BlockInfo))
    if dst.blocks == NULL:
        raise MemoryError()
    dst.n_blocks = nb_new
    dst.cap_blocks = nb_new
    dst.entry_block = _model_dense_get(new_bid, entry_pb)

    place_map = {}
    arg_cursor = 0
    cdef int32_t phi_first, phi_cnt
    for k in range(nb_new):
        pb = <int32_t>rpo[k]
        inclist = <list>incoming_new[k]
        ninc = len(inclist)
        phi_first = -1
        phi_cnt = 0
        ni = <int32_t>block_start[k]
        for it in <list>block_items[k]:
            dst.instrs[ni].block = k
            dst.instrs[ni].arg_start = arg_cursor
            if <str>it[0] == "np":
                opmap = <dict>it[3]
                for pair in inclist:
                    dst.args[arg_cursor] = <uint32_t>_resolve_vref(opmap[pair[1]], oldmap, tokenmap)
                    arg_cursor += 1
                dst.instrs[ni].op = OPX_PHI
                dst.instrs[ni].flags = 0
                dst.instrs[ni].aux = <int32_t>it[2]
                dst.instrs[ni].nargs = <int16_t>ninc
                if phi_first == -1:
                    phi_first = ni
                phi_cnt += 1
            else:
                ov = <int32_t>it[1]
                op = src.instrs[ov].op
                if op == OPX_PHI:
                    opmap = <dict>it[2]
                    for pair in inclist:
                        dst.args[arg_cursor] = <uint32_t>_resolve_vref(opmap[pair[1]], oldmap, tokenmap)
                        arg_cursor += 1
                    dst.instrs[ni].op = OPX_PHI
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = src.instrs[ov].aux
                    dst.instrs[ni].nargs = <int16_t>ninc
                    if phi_first == -1:
                        phi_first = ni
                    phi_cnt += 1
                elif op == OPX_CONST:
                    dst.instrs[ni].op = OPX_CONST
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = src.instrs[ov].aux
                    dst.instrs[ni].nargs = 0
                elif op == OPX_UNDEF:
                    dst.instrs[ni].op = OPX_UNDEF
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = -1
                    dst.instrs[ni].nargs = 0
                elif op == OPX_GET:
                    pid = _remap_place_model(dst, src, src.instrs[ov].aux, oldmap, place_map)
                    dst.instrs[ni].op = OPX_GET
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = pid
                    dst.instrs[ni].nargs = 0
                elif op == OPX_SET:
                    val_new = _model_dense_get(oldmap, <int32_t>src.args[src.instrs[ov].arg_start])
                    pid = _remap_place_model(dst, src, src.instrs[ov].aux, oldmap, place_map)
                    dst.args[arg_cursor] = <uint32_t>val_new
                    arg_cursor += 1
                    dst.instrs[ni].op = OPX_SET
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = pid
                    dst.instrs[ni].nargs = 1
                else:
                    astart = src.instrs[ov].arg_start
                    nn = src.instrs[ov].nargs
                    for kk in range(nn):
                        dst.args[arg_cursor] = <uint32_t>_model_dense_get(
                            oldmap, <int32_t>src.args[astart + kk]
                        )
                        arg_cursor += 1
                    dst.instrs[ni].op = <uint16_t>op
                    dst.instrs[ni].flags = src.instrs[ov].flags
                    dst.instrs[ni].aux = src.instrs[ov].aux
                    dst.instrs[ni].nargs = <int16_t>nn
            ni += 1
        dst.blocks[k].instr_start = <int32_t>block_start[k]
        dst.blocks[k].instr_count = len(<list>block_items[k])
        dst.blocks[k].phi_start = phi_first if phi_cnt > 0 else <int32_t>block_start[k]
        dst.blocks[k].phi_count = phi_cnt
        dst.blocks[k].rpo = k
        dst.blocks[k].idom = -1
        dst.blocks[k].edge_start = <int32_t>block_edge_start[k]
        dst.blocks[k].edge_count = <int32_t>block_edge_count[k]
        tref = (<dict>pblocks[pb])["test"]
        has_value_edge = False
        for espec in <list>(<dict>pblocks[pb])["edges"]:
            if <int32_t>espec[1] == EDGE_COND_VALUE:
                has_value_edge = True
                break
        if tref is not None and has_value_edge:
            dst.blocks[k].test_val = _resolve_vref(tref, oldmap, tokenmap)
        else:
            dst.blocks[k].test_val = -1
    dst.n_args = arg_cursor

    cdef int32_t nen = len(new_edges)
    dst.edges = <Edge*>malloc(<size_t>(nen if nen > 0 else 1) * sizeof(Edge))
    if dst.edges == NULL:
        raise MemoryError()
    for i in range(nen):
        ne_t = new_edges[i]
        dst.edges[i].src = <int32_t>ne_t[0]
        dst.edges[i].dst = <int32_t>ne_t[1]
        dst.edges[i].cond_kind = <uint8_t>ne_t[2]
        dst.edges[i].cond = <double>ne_t[3]
        dst.edges[i].cond_is_int = <uint8_t>ne_t[4]
    dst.n_edges = nen
    dst.cap_edges = nen

    if src.undef_val >= 0 and src.undef_val < len(oldmap) and <int32_t>oldmap[src.undef_val] >= 0:
        dst.undef_val = <int32_t>oldmap[src.undef_val]
    else:
        dst.undef_val = -1
    widened = set()
    if src._ssa_undef:
        for wv in src._ssa_undef:
            if 0 <= wv < len(oldmap) and <int32_t>oldmap[wv] >= 0:
                widened.add(<int32_t>oldmap[wv])
    dst._ssa_undef = widened

    return dst


# ---- LICM -----------------------------------------------------------------
# Loop forest from dominators + back edges. For each loop (inner-first), hoist
# pure / effectively-pure (non-writable static real-block reads), loop-invariant
# values whose EFFECTIVE cost (runtime cost model) is >= 4 into a preheader.
#
# Placement gate. A hoist root's def block must dominate every latch, so it is
# reached on the way round the loop, though not that the loop runs at all (a
# zero-trip loop can skip the body). An op that can fault (_licm_can_fault) must
# also dominate every exiting block, proving the body runs whenever the preheader
# does: a Divide lifted out of `for _ in range(n): ... / n` would otherwise divide
# by n == 0 where the source never does.
#
# Effective cost: runtime-constant subtrees (pure ops over OPX_CONST +
# PLACE_RUNTIME_CONST reads) cost 1, so they NEVER hoist -- hoisting one to a
# preheader temp would defeat the runtime's own constant folding of the tree.
# This effective-cost walk duplicates the one in lower.pyx (a cimport would create
# a midend<->lower cycle); the two stay aligned with the runtime cost model.


cdef bint _licm_is_rtc(Func f, int32_t v, dict memo) except -1:
    # True iff the whole subtree rooted at v is runtime-constant.
    cached = memo.get(v)
    if cached is not None:
        return <bint>cached
    cdef uint16_t op = f.instrs[v].op
    cdef int32_t astart, n, k, pid
    cdef bint r = False
    if op == OPX_CONST:
        r = True
    elif op == OPX_GET:
        pid = f.instrs[v].aux
        r = (f.places[pid].flags & PLACE_RUNTIME_CONST) != 0
    elif op < OP_RUNTIME_COUNT and (f.instrs[v].flags & FLAG_PURE):
        r = True
        astart = f.instrs[v].arg_start
        n = f.instrs[v].nargs
        for k in range(n):
            if not _licm_is_rtc(f, <int32_t>f.args[astart + k], memo):
                r = False
                break
    memo[v] = r
    return r


cdef int32_t _licm_eff_cost(Func f, int32_t v, dict memo, dict memo_rtc) except -1:
    # Effective cost (runtime cost model), with the runtime-constant refinement.
    # Memoised per value id.
    cached = memo.get(v)
    if cached is not None:
        return <int32_t>cached
    if _licm_is_rtc(f, v, memo_rtc):
        memo[v] = 1
        return 1
    cdef uint16_t op = f.instrs[v].op
    cdef int32_t astart, n, k, pid, iv, c
    if op == OPX_CONST:
        c = 1
    elif op == OPX_UNDEF:
        c = 3
    elif op == OPX_GET:
        pid = f.instrs[v].aux
        c = 1
        if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
            c += _licm_eff_cost(f, f.places[pid].block_ref, memo, memo_rtc)
        else:
            c += 1
        iv = f.places[pid].index_val
        if iv < 0:
            c += 1
        else:
            c += _licm_eff_cost(f, iv, memo, memo_rtc)
    elif op < OP_RUNTIME_COUNT and (f.instrs[v].flags & FLAG_PURE):
        c = 1
        astart = f.instrs[v].arg_start
        n = f.instrs[v].nargs
        for k in range(n):
            c += _licm_eff_cost(f, <int32_t>f.args[astart + k], memo, memo_rtc)
    else:
        # phi / impure / Random -- a materialized scalar value reference.
        c = 3
    memo[v] = c
    return c


cdef bint _licm_hoist_kind(Func f, int32_t v) noexcept nogil:
    cdef uint16_t op = f.instrs[v].op
    cdef int32_t pid
    if op == OPX_GET:
        pid = f.instrs[v].aux
        return f.places[pid].kind == PLACE_REAL_BLOCK and not (f.places[pid].flags & PLACE_WRITABLE)
    if op < OP_RUNTIME_COUNT and (f.instrs[v].flags & FLAG_PURE):
        return True
    return False


cdef inline bint _licm_const_at(Func f, int32_t v, int32_t k, double* out) noexcept nogil:
    # Caller must have checked nargs.
    cdef int32_t a = <int32_t>f.args[f.instrs[v].arg_start + k]
    if f.instrs[a].op != OPX_CONST:
        return False
    out[0] = f.consts[f.instrs[a].aux]
    return True


cdef bint _licm_can_fault(Func f, int32_t v) noexcept nogil:
    # True where the oracle's interpret.py handler for v raises, so evaluating v on a
    # path the source never takes turns a working program into an oracle error. One
    # deliberate narrowing: Trunc / Floor / Ceil / Round and Sin / Cos / Tan raise only
    # on an infinite or NaN operand. The oracle can still produce inf/NaN silently
    # (f64 overflow, inf - inf), so hoisting such a tree over a zero-trip loop is an
    # accepted residual; listing these ops would sink whole invariant trees back into
    # the loop to close it.
    #
    # Memory reads: the oracle's get() asserts the block id and the address are
    # integers and the address is in [0, 65535], so only a static-block read at a
    # compile-time-constant address in range is free to speculate.
    cdef uint16_t op = f.instrs[v].op
    cdef int32_t n = f.instrs[v].nargs
    cdef int32_t pid
    cdef double lo, hi
    if op == OPX_GET:
        pid = f.instrs[v].aux
        if f.places[pid].kind == PLACE_DYNAMIC_BLOCK or f.places[pid].index_val >= 0:
            return True
        return not (0 <= f.places[pid].offset <= 65535)
    if op >= OP_RUNTIME_COUNT:
        return False
    if op == OP_Divide or op == OP_Mod or op == OP_Rem:
        # A literal nonzero divisor cannot raise. Two-operand form only: reduce_args
        # folds left to right, so a longer chain divides by its middle operands too.
        return not (n == 2 and _licm_const_at(f, v, 1, &hi) and hi != 0.0)
    if op == OP_Unlerp or op == OP_UnlerpClamped:
        # Divides by hi - lo.
        return not (n == 3 and _licm_const_at(f, v, 0, &lo) and _licm_const_at(f, v, 1, &hi) and hi != lo)
    if op == OP_Remap or op == OP_RemapClamped:
        # Divides by from_max - from_min.
        return not (n == 5 and _licm_const_at(f, v, 0, &lo) and _licm_const_at(f, v, 1, &hi) and hi != lo)
    return (
        op == OP_Power                                             # 0 ** negative, negative ** fractional, overflow
        or op == OP_Log or op == OP_Arcsin or op == OP_Arccos      # math_1 domain error
        or op == OP_Sinh or op == OP_Cosh                          # math_1: overflow from a finite argument
    )


cdef list _licm_operands(Func f, int32_t v):
    # Value ids this value directly consumes (for the hoist-set closure).
    cdef int32_t pid, astart, n, k
    res = []
    if f.instrs[v].op == OPX_GET:
        pid = f.instrs[v].aux
        if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
            res.append(f.places[pid].block_ref)
        if f.places[pid].index_val >= 0:
            res.append(f.places[pid].index_val)
        return res
    astart = f.instrs[v].arg_start
    n = f.instrs[v].nargs
    for k in range(n):
        res.append(<int32_t>f.args[astart + k])
    return res


cdef inline int32_t _licm_block(Func f, dict placed, int32_t v) except -1:
    # A split preheader dominates exactly the old blocks its header
    # dominates. A reused predecessor also dominates itself, but its only
    # edge goes to the child, so it cannot be an ancestor latch or exit.
    pos = placed.get(v)
    if pos is None:
        return f.instrs[v].block
    return <int32_t>pos[0]


cdef bint _licm_speculatable(
    Func f, Dominators D, LoopForest F, int32_t L, int32_t v, dict inv, list exits, dict memo, dict placed
) except -1:
    # True iff v and every in-loop invariant value the hoist closure would take with
    # it may run unconditionally in the preheader: each faulting op among them
    # dominates every exiting block, so entering the loop reaches it. An operand
    # defined outside the loop already ran before the preheader. A loop with no
    # exiting block never terminates, so nothing in it is provably reached.
    cached = memo.get(v)
    if cached is not None:
        return <bint>cached
    cdef int32_t a, b, u
    cdef bint r = True
    if _licm_can_fault(f, v):
        b = _licm_block(f, placed, v)
        r = len(exits) > 0
        for u in exits:
            if not D.dominates(b, u):
                r = False
                break
    if r:
        for a in _licm_operands(f, v):
            if not F.in_loop(L, f.instrs[a].block):
                continue
            if not <bint>inv.get(a, False):
                continue
            if not _licm_speculatable(f, D, F, L, a, inv, exits, memo, placed):
                r = False
                break
    memo[v] = r
    return r


cdef bint _licm_operand_inv(Func f, LoopForest F, int32_t L, int32_t a, dict inv) except -1:
    # An operand is loop-invariant if defined outside the loop, or invariant itself.
    if not F.in_loop(L, f.instrs[a].block):
        return True
    return <bint>inv.get(a, False)


cdef bint _licm_is_invariant(Func f, LoopForest F, int32_t L, int32_t v, dict inv) except -1:
    cdef uint16_t op = f.instrs[v].op
    cdef int32_t pid, astart, n, k, iv
    if op == OPX_PHI:
        return False
    if op == OPX_UNDEF or op == OPX_CONST:
        return True
    if op == OPX_GET:
        pid = f.instrs[v].aux
        if f.places[pid].kind != PLACE_REAL_BLOCK:
            return False
        if f.places[pid].flags & PLACE_WRITABLE:
            return False
        iv = f.places[pid].index_val
        if iv >= 0 and not _licm_operand_inv(f, F, L, iv, inv):
            return False
        return True
    if op < OP_RUNTIME_COUNT and (f.instrs[v].flags & FLAG_PURE):
        astart = f.instrs[v].arg_start
        n = f.instrs[v].nargs
        for k in range(n):
            if not _licm_operand_inv(f, F, L, <int32_t>f.args[astart + k], inv):
                return False
        return True
    return False


cdef list _incoming_by_block(Func f):
    # incoming[b] = ascending-global-edge-index list of edges with dst == b (the
    # phi operand <-> incoming-edge contract order).
    cdef list incoming = [[] for _ in range(f.n_blocks)]
    cdef int32_t e
    for e in range(f.n_edges):
        (<list>incoming[f.edges[e].dst]).append(e)
    return incoming


def _phi_opmap_src(Func f, int32_t vid, list incoming):
    # {src_edge_index: ("o", operand_vid)} for a phi, by incoming-edge order.
    cdef int32_t astart = f.instrs[vid].arg_start
    cdef int32_t nargs = f.instrs[vid].nargs
    cdef int32_t k
    cdef list inc = <list>incoming[f.instrs[vid].block]
    opmap = {}
    for k in range(nargs):
        opmap[<int32_t>inc[k]] = ("o", <int32_t>f.args[astart + k])
    return opmap


cdef tuple _licm_plan_loop(Func f, Dominators D, LoopForest F, int32_t L, dict placed):
    cdef int32_t header = F.header[L]
    cdef int32_t entry = f.entry_block
    cdef int32_t e, u, vid, b, a, location
    cdef int32_t w, bit, base, istart, icount
    cdef int64_t body_off
    cdef uint64_t word
    if header == entry:
        return None

    # Collect latches from incoming edges and exits during the body walk.
    latches = []
    for e in range(D.pred_head[header], D.pred_head[header + 1]):
        u = D.pred_src[e]
        if D.dominates(header, u):
            latches.append(u)
    exits = []

    # invariant set: single forward pass over loop-body values (operands of a
    # non-phi value have strictly smaller ids, so one pass suffices; phis are
    # never invariant and break any cycle). The bitset walk visits vids ascending
    # via the arena layout contract (ir.pxd: block instr slices partition the
    # stream in block-id order, ids == RPO); a producer violating that would only
    # cause missed hoists (unvisited operand -> non-invariant), never an unsound one.
    inv = {}
    body_off = <int64_t>L * F.nwb
    for w in range(F.nwb):
        word = F.body[body_off + w]
        if word == 0:
            continue
        base = w << 6
        for bit in range(64):
            if not ((word >> bit) & <uint64_t>1):
                continue
            b = base + bit
            for e in range(f.blocks[b].edge_start, f.blocks[b].edge_start + f.blocks[b].edge_count):
                if not F.in_loop(L, f.edges[e].dst):
                    exits.append(b)
                    break
            istart = f.blocks[b].instr_start
            icount = f.blocks[b].instr_count
            for vid in range(istart, istart + icount):
                inv[vid] = _licm_is_invariant(f, F, L, vid, inv)

    # hoist roots: invariant, hoistable kind, latch-dominating, speculatable, cost >= 4.
    memo_cost = {}
    memo_rtc = {}
    memo_spec = {}
    roots = []
    for w in range(F.nwb):
        word = F.body[body_off + w]
        if word == 0:
            continue
        base = w << 6
        for bit in range(64):
            if not ((word >> bit) & <uint64_t>1):
                continue
            b = base + bit
            istart = f.blocks[b].instr_start
            icount = f.blocks[b].instr_count
            for vid in range(istart, istart + icount):
                if not <bint>inv.get(vid, False):
                    continue
                if not _licm_hoist_kind(f, vid):
                    continue
                location = _licm_block(f, placed, vid)
                guaranteed = True
                for u in latches:
                    if not D.dominates(location, u):
                        guaranteed = False
                        break
                if not guaranteed:
                    continue
                if not _licm_speculatable(f, D, F, L, vid, inv, exits, memo_spec, placed):
                    continue
                if _licm_eff_cost(f, vid, memo_cost, memo_rtc) < 4:
                    continue
                roots.append(vid)
    if not roots:
        return None

    # closure over in-loop (invariant) operands so the preheader is self-contained.
    H = set()
    work = list(roots)
    while work:
        v = <int32_t>work.pop()
        if v in H:
            continue
        if not F.in_loop(L, f.instrs[v].block):
            continue
        if not <bint>inv.get(v, False):
            continue
        H.add(v)
        for a in _licm_operands(f, v):
            work.append(a)
    if not H:
        return None

    return (L, header, H)


cdef tuple _licm_plan_topology(Func f, LoopForest F, int32_t L, list incoming):
    cdef int32_t header = F.header[L]
    cdef int32_t e, pred, reuse_pre = -1
    entry_edges = []
    back_edges = []
    for e in <list>incoming[header]:
        if F.in_loop(L, f.edges[e].src):
            back_edges.append(e)
        else:
            entry_edges.append(e)
    if len(entry_edges) == 1:
        pred = f.edges[<int32_t>entry_edges[0]].src
        if f.blocks[pred].edge_count == 1 and f.blocks[pred].phi_count == 0:
            reuse_pre = pred
    return (entry_edges, back_edges, reuse_pre)


cdef Func _licm_apply_batch(Func f, LoopForest F, list loops, dict placed):
    cdef int32_t nb = f.n_blocks
    cdef int32_t b, vid, istart, icount, es, ec, e, header, L
    cdef list incoming = _incoming_by_block(f)
    hoists = {}
    for vid in sorted(placed, key=placed.__getitem__):
        hoists.setdefault(placed[vid][0], []).append(("i", vid, None))

    pblocks = []
    for b in range(nb):
        items = []
        istart = f.blocks[b].instr_start
        icount = f.blocks[b].instr_count
        for vid in range(istart, istart + icount):
            if vid in placed:
                continue
            if f.instrs[vid].op == OPX_PHI:
                items.append(("i", vid, _phi_opmap_src(f, vid, incoming)))
            else:
                items.append(("i", vid, None))
        test = ("o", f.blocks[b].test_val) if f.blocks[b].test_val >= 0 else None
        edges = []
        es = f.blocks[b].edge_start
        ec = f.blocks[b].edge_count
        for e in range(es, es + ec):
            edges.append([f.edges[e].dst, f.edges[e].cond_kind, f.edges[e].cond, f.edges[e].cond_is_int, e])
        pblocks.append({"items": items, "test": test, "edges": edges})

    # Each split redirects only original entry edges of its own header.
    # Keep the preheader and its phis even if an ancestor took every value.
    for L in loops:
        header = F.header[L]
        topology = _licm_plan_topology(f, F, L, incoming)
        entry_edges = <list>topology[0]
        back_edges = <list>topology[1]
        reuse_pre = <int32_t>topology[2]
        if not entry_edges:
            raise AssertionError("non-entry loop header has no entry edge")
        hoist_items = hoists.get(header, [])
        if reuse_pre >= 0:
            (<dict>pblocks[reuse_pre])["items"].extend(hoist_items)
            continue

        pre_pb = len(pblocks)
        p_key = ("licm_pre", header)
        pre_phis = []
        tok_ctr = 0
        header_pb = <dict>pblocks[header]
        new_header_items = []
        for it in <list>header_pb["items"]:
            if <str>it[0] == "i" and f.instrs[<int32_t>it[1]].op == OPX_PHI:
                old_opmap = <dict>it[2]
                if len(entry_edges) == 1:
                    pre_operand = old_opmap[entry_edges[0]]
                else:
                    tok = ("licm_np", header, tok_ctr)
                    tok_ctr += 1
                    np_opmap = {edge: old_opmap[edge] for edge in entry_edges}
                    pre_phis.append(("np", tok, f.instrs[<int32_t>it[1]].aux, np_opmap))
                    pre_operand = ("n", tok)
                new_opmap = {p_key: pre_operand}
                for e in back_edges:
                    new_opmap[e] = old_opmap[e]
                new_header_items.append(("i", <int32_t>it[1], new_opmap))
            else:
                new_header_items.append(it)
        header_pb["items"] = new_header_items
        for e in entry_edges:
            src_b = f.edges[e].src
            for espec in <list>(<dict>pblocks[src_b])["edges"]:
                if espec[4] == e:
                    espec[0] = pre_pb
                    break
        pblocks.append({
            "items": list(pre_phis) + hoist_items,
            "test": None,
            "edges": [[header, EDGE_COND_NONE, 0.0, 0, p_key]],
        })
    return _emit_from_model(f, pblocks, f.entry_block)


def _licm_pass_once(Func f, int32_t max_plans=2147483647, batch_count=None):
    cdef Dominators D = compute_dominators(f)
    cdef LoopForest F = compute_loops(f, D)
    cdef int32_t nl = F.n_loops
    cdef int32_t L
    if nl == 0:
        return None
    # Loop ids follow ascending header RPO. In descending order, earlier
    # plans are disjoint or strictly inside the loop under consideration.
    # A child's preheader stays in all its ancestors. It changes no original
    # operand's membership, latch or exit, and new phis are never invariant.
    # Thus only placement (dominance and instruction order) needs updating.
    cdef int32_t header, v, j
    cdef bint restart = False
    loops = []
    placed = {}  # value -> (header, 0, rank), before (original block, 1, value)
    for L in range(nl - 1, -1, -1):
        plan = _licm_plan_loop(f, D, F, L, placed)
        if plan is None:
            continue
        loops.append(L)
        header = F.header[L]
        # A preheader follows any existing predecessor values and immediately
        # precedes the header. Preserve this order on a second move outward.
        items = sorted(plan[2], key=lambda x: placed.get(x, (f.instrs[<int32_t>x].block, 1, x)))
        for j, v in enumerate(items):
            placed[v] = (header, 0, j)
            # A faulting operand moved out of a descendant no longer needs
            # to dominate its exits. Revisit that loop before its ancestors
            # can take a newly speculatable consumer.
            if F.innermost[f.instrs[v].block] != L and _licm_can_fault(f, v):
                restart = True
        if restart or len(loops) >= max_plans:
            break
    if not loops:
        if batch_count is not None:
            batch_count[0] = 0
        return None
    if batch_count is not None:
        batch_count[0] = len(loops)
    return _licm_apply_batch(f, F, loops, placed)


def _run_licm(Func f):
    cur = f
    any_changed = False
    cdef int32_t cap = f.n_instrs + f.n_blocks + 16
    cdef int32_t iters = 0
    while iters < cap:
        batch_count = [0]
        nf = _licm_pass_once(<Func>cur, cap - iters, batch_count)
        if nf is None:
            break
        iters += <int32_t>batch_count[0]
        cur = nf
        any_changed = True
    return (cur, any_changed)


# ---- rewrite_switch -------------------------------------------------------
# Two rewrites: (1) a two-way block {VALUE 0 -> false, NONE ->
# true} whose test is Equal(x, C) with C an OPX_CONST becomes test=x with the true
# edge carrying cond=C and the false edge becoming the NONE default; (2) chain
# splicing: while the default target is an empty single-pred block with the same
# test, splice its cases up (dropping duplicate conds) and let it die. Runs on SSA
# via the general model builder _emit_from_model, rebuilding tests + edges and
# relocating escaping consts to entry.


cdef bint _rsw_block_empty(Func f, int32_t b) noexcept nogil:
    cdef int32_t i, istart, icount
    if f.blocks[b].phi_count > 0:
        return False
    istart = f.blocks[b].instr_start
    icount = f.blocks[b].instr_count
    for i in range(istart, istart + icount):
        # A side-effecting instr can lack FLAG_STMT_ROOT (see _run_dce); splicing the block away would delete it.
        if f.instrs[i].flags & (FLAG_STMT_ROOT | FLAG_SIDE_EFFECT):
            return False
    return True


def _rsw_ext_ref(Func f):
    # Set of value ids referenced from a block OTHER than their defining block
    # (operands, phi operands, block tests, and dynamic place index/block refs).
    # A chain block that is empty of statements/phis may still *define* a value
    # (a short-circuit Equal, or -- because SSA places consts in a dominator block
    # -- a downstream phi-operand const) used by a survivor; splicing it away would
    # orphan that value. Consts are freely relocatable (moved to entry on splice);
    # a non-const external reference makes the block un-spliceable.
    cdef int32_t i, bi, op, astart, k, a, pid, iv, br, b, tv
    ext = set()
    for i in range(f.n_instrs):
        bi = f.instrs[i].block
        op = f.instrs[i].op
        astart = f.instrs[i].arg_start
        for k in range(f.instrs[i].nargs):
            a = <int32_t>f.args[astart + k]
            if f.instrs[a].block != bi:
                ext.add(a)
        if op == OPX_GET or op == OPX_SET:
            pid = f.instrs[i].aux
            iv = f.places[pid].index_val
            if iv >= 0 and f.instrs[iv].block != bi:
                ext.add(iv)
            if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
                br = f.places[pid].block_ref
                if f.instrs[br].block != bi:
                    ext.add(br)
    for b in range(f.n_blocks):
        tv = f.blocks[b].test_val
        if tv >= 0 and f.instrs[tv].block != b:
            ext.add(tv)
    return ext


cdef bint _rsw_relocatable(Func f, int32_t nxt, set ext) except -1:
    # nxt is spliceable iff every value it defines that is referenced externally is
    # an OPX_CONST (relocatable to entry).
    cdef int32_t vid, istart = f.blocks[nxt].instr_start, icount = f.blocks[nxt].instr_count
    for vid in range(istart, istart + icount):
        if vid in ext and f.instrs[vid].op != OPX_CONST:
            return False
    return True


def _rsw_splice_safe(Func f, list kept, list nxt_edges, list rank_by_edge):
    # Refuse a splice that would give the head parallel edges to one target
    # carrying unequal phi operands. Phi operands correspond to incoming edges in
    # ascending original edge-index order, and each mutable edge retains that index
    # as ``key``. Compare those operands directly; where an operand was defined is
    # not enough, because nxt can copy a different head-defined value into the phi.
    cdef int32_t t, ps, pc, p, astart, head_key, nxt_key
    cdef int32_t head_arg, nxt_arg
    # Match the splice's duplicate-condition filtering so an unreachable edge that
    # will be dropped cannot unnecessarily prevent an otherwise safe rewrite.
    existing = set()
    for ed in kept:
        if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE:
            existing.add((<dict>ed)["cond"])
    surviving_nxt = []
    for ed in nxt_edges:
        if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE and (<dict>ed)["cond"] in existing:
            continue
        surviving_nxt.append(ed)
        if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE:
            existing.add((<dict>ed)["cond"])

    b_targets = set()
    for ed in kept:
        b_targets.add(<int32_t>(<dict>ed)["dst"])
    for ed in surviving_nxt:
        t = <int32_t>(<dict>ed)["dst"]
        if t not in b_targets:
            continue
        pc = f.blocks[t].phi_count
        if pc == 0:
            continue
        ps = f.blocks[t].phi_start
        for p in range(ps, ps + pc):
            astart = f.instrs[p].arg_start
            nxt_key = <int32_t>(<dict>ed)["key"]
            nxt_arg = <int32_t>f.args[astart + <int32_t>rank_by_edge[nxt_key]]
            for head_ed in kept:
                if <int32_t>(<dict>head_ed)["dst"] != t:
                    continue
                head_key = <int32_t>(<dict>head_ed)["key"]
                head_arg = <int32_t>f.args[astart + <int32_t>rank_by_edge[head_key]]
                if head_arg != nxt_arg:
                    return False
    return True


def _rsw_rpo(list out, int32_t entry, int32_t nb):
    visited = [False] * nb
    post = []
    stack = [(entry, 0)]
    visited[entry] = True
    cdef int32_t node, idx
    while stack:
        top = stack[len(stack) - 1]
        node = <int32_t>top[0]
        idx = <int32_t>top[1]
        edges = <list>out[node]
        if idx < len(edges):
            stack[len(stack) - 1] = (node, idx + 1)
            ch = <int32_t>(<dict>edges[idx])["dst"]
            if not <bint>visited[ch]:
                visited[ch] = True
                stack.append((ch, 0))
        else:
            post.append(node)
            stack.pop()
    return list(reversed(post))


def _run_rewrite_switch(Func f):
    cdef int32_t nb = f.n_blocks
    cdef int32_t b, e, es, ec, tv, a0, a1, const_v, other_v, _d
    cdef int32_t entry = f.entry_block
    cdef bint changed = False
    cdef list ic = [0] * nb

    # mutable edge model.
    out = [[] for _ in range(nb)]
    for b in range(nb):
        es = f.blocks[b].edge_start
        ec = f.blocks[b].edge_count
        for e in range(es, es + ec):
            (<list>out[b]).append({
                "dst": f.edges[e].dst, "ck": f.edges[e].cond_kind,
                "cond": f.edges[e].cond, "ci": f.edges[e].cond_is_int, "key": e,
            })
    test_val = [f.blocks[b].test_val for b in range(nb)]

    # Original edge index -> operand position in a destination phi. Mutable edges
    # retain their original index as ``key`` throughout splicing.
    rank_by_edge = [0] * f.n_edges
    for e in range(f.n_edges):
        _d = f.edges[e].dst
        rank_by_edge[e] = ic[_d]
        ic[_d] = <int32_t>ic[_d] + 1

    # (1) ifs_to_switch.
    for b in range(nb):
        edges = <list>out[b]
        if len(edges) != 2:
            continue
        val_edge = None
        none_edge = None
        for ed in edges:
            if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE and (<dict>ed)["cond"] == 0.0:
                val_edge = <dict>ed
            elif <int32_t>(<dict>ed)["ck"] == EDGE_COND_NONE:
                none_edge = <dict>ed
        if val_edge is None or none_edge is None:
            continue
        tv = <int32_t>test_val[b]
        if tv < 0 or f.instrs[tv].op != OP_Equal or f.instrs[tv].nargs != 2:
            continue
        a0 = <int32_t>f.args[f.instrs[tv].arg_start]
        a1 = <int32_t>f.args[f.instrs[tv].arg_start + 1]
        if f.instrs[a0].op == OPX_CONST:
            const_v = a0
            other_v = a1
        elif f.instrs[a1].op == OPX_CONST:
            other_v = a0
            const_v = a1
        else:
            continue
        test_val[b] = other_v
        none_edge["ck"] = EDGE_COND_VALUE
        none_edge["cond"] = f.consts[f.instrs[const_v].aux]
        none_edge["ci"] = 1 if (f.instrs[const_v].flags & FLAG_CONST_IS_INT) else 0
        val_edge["ck"] = EDGE_COND_NONE
        val_edge["cond"] = 0.0
        val_edge["ci"] = 0
        changed = True

    # (2) combine_blocks: splice same-test empty single-pred default chains.
    ext = _rsw_ext_ref(f)
    # Per-block incoming-edge count over the mutable model, maintained
    # incrementally across splices so the single-predecessor test is O(1).
    # Seeding from the marshaled edges is valid because (1) rewrites edge
    # conds in place and never changes an edge's dst.
    processed = set()
    queue = [entry]
    while queue:
        b = <int32_t>queue.pop()
        if b in processed:
            continue
        processed.add(b)
        for ed in <list>out[b]:
            queue.append(<int32_t>(<dict>ed)["dst"])
        default = None
        for ed in <list>out[b]:
            if <int32_t>(<dict>ed)["ck"] == EDGE_COND_NONE:
                default = <dict>ed
                break
        if default is None:
            continue
        nxt = <int32_t>default["dst"]
        if b == nxt or nxt == entry:
            continue
        if <int32_t>test_val[b] < 0 or test_val[b] != test_val[nxt]:
            continue
        if not _rsw_block_empty(f, nxt):
            continue
        if <int32_t>ic[nxt] > 1:
            continue
        # splice-safety: nxt must define no non-const value used by a survivor
        # (see _rsw_ext_ref). Escaping consts are relocated to entry below.
        if not _rsw_relocatable(f, nxt, ext):
            continue
        kept = [ed for ed in <list>out[b] if ed is not default]
        # splice-safety: refuse if it would create parallel edges from b to a
        # shared successor carrying unequal phi operands (see _rsw_splice_safe).
        if not _rsw_splice_safe(f, kept, <list>out[nxt], rank_by_edge):
            continue
        # splice.
        existing = set()
        for ed in kept:
            if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE:
                existing.add((<dict>ed)["cond"])
        for ed in <list>out[nxt]:
            # Each of nxt's edges leaves nxt; keep ``ic`` in step as edges move
            # from nxt to b (net zero) or are dropped as duplicates (net -1).
            _d = <int32_t>(<dict>ed)["dst"]
            ic[_d] = <int32_t>ic[_d] - 1
            if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE and (<dict>ed)["cond"] in existing:
                continue  # duplicate cond: unreachable, drop
            kept.append(ed)
            ic[_d] = <int32_t>ic[_d] + 1
            if <int32_t>(<dict>ed)["ck"] == EDGE_COND_VALUE:
                existing.add((<dict>ed)["cond"])
        out[b] = kept
        out[nxt] = []  # nxt is now unreachable
        ic[nxt] = <int32_t>ic[nxt] - 1  # default edge b->nxt removed
        changed = True
        processed.discard(b)
        queue.append(b)

    if not changed:
        return (f, False)

    # apply: build a value model reflecting the mutated tests + edges, relocating
    # any externally-referenced const from a now-unreachable block into entry (its
    # own block dies but its value is still a live phi operand / operand elsewhere),
    # then rebuild via the general model builder.
    reach = set(_rsw_rpo(out, entry, nb))
    pblocks = []
    cdef int32_t vid, istart, icount
    cdef list incoming = _incoming_by_block(f)
    for b in range(nb):
        items = []
        istart = f.blocks[b].instr_start
        icount = f.blocks[b].instr_count
        for vid in range(istart, istart + icount):
            if f.instrs[vid].op == OPX_PHI:
                items.append(("i", vid, _phi_opmap_src(f, vid, incoming)))
            else:
                items.append(("i", vid, None))
        tv2 = <int32_t>test_val[b]
        test = ("o", tv2) if tv2 >= 0 else None
        edges = []
        for ed in <list>out[b]:
            edges.append([
                <int32_t>(<dict>ed)["dst"], <int32_t>(<dict>ed)["ck"],
                <double>(<dict>ed)["cond"], <int32_t>(<dict>ed)["ci"], <int32_t>(<dict>ed)["key"],
            ])
        pblocks.append({"items": items, "test": test, "edges": edges})
    relocate = []
    for b in range(nb):
        if b in reach:
            continue
        istart = f.blocks[b].instr_start
        icount = f.blocks[b].instr_count
        for vid in range(istart, istart + icount):
            if f.instrs[vid].op == OPX_CONST and vid in ext:
                relocate.append(vid)
    if relocate:
        (<dict>pblocks[entry])["items"].extend([("i", v, None) for v in relocate])
    newf = _emit_from_model(f, pblocks, entry)
    return (newf, True)


def _run_sccp(Func f):
    cdef _SCCP sc = _SCCP(f)
    sc.run()
    order, keep_instr, const_override, out_spec, changed = sc.decisions()
    if not changed:
        return (f, False)
    newf = _build_compacted(f, order, keep_instr, const_override, out_spec)
    # Edge pruning can leave single-operand phis; collapse them so SCCP's SSA
    # output has no degenerate phis (the dead phi instrs are dropped by DCE).
    _collapse_trivial_phis(<Func>newf)
    return (newf, True)


# --------------------------------------------------------------------------
# Pass entry points + the change-driven round.
# --------------------------------------------------------------------------

cdef Func sccp(Func func):
    res = _run_sccp(func)
    return <Func>res[0]


cdef Func gvn(Func func):
    res = _run_gvn_inplace(func)
    return <Func>res[0]


cdef Func dce(Func func):
    res = _run_dce(func)
    return <Func>res[0]


cdef Func licm(Func func):
    res = _run_licm(func)
    return <Func>res[0]


cdef Func rewrite_switch(Func func):
    res = _run_rewrite_switch(func)
    return <Func>res[0]


# --------------------------------------------------------------------------
# Op-level Pointed/Shifted read-modify-write fusion.
# Runs on SSA AFTER GVN (so identical address args share value ids) and BEFORE
# DCE (which reaps the orphaned GetPointed/BinOp). The frontend never emits
# Pointed/Shifted ops, so this currently never fires -- it is guarded by a
# cheap pre-scan so the common (no-such-op) case allocates nothing.
# --------------------------------------------------------------------------

cdef inline int32_t _fused_ptr_op(uint16_t binop, bint shifted) noexcept nogil:
    if not shifted:
        if binop == <uint16_t>OP_Add:
            return OP_SetAddPointed
        if binop == <uint16_t>OP_Subtract:
            return OP_SetSubtractPointed
        if binop == <uint16_t>OP_Multiply:
            return OP_SetMultiplyPointed
        if binop == <uint16_t>OP_Divide:
            return OP_SetDividePointed
        if binop == <uint16_t>OP_Mod:
            return OP_SetModPointed
        if binop == <uint16_t>OP_Rem:
            return OP_SetRemPointed
        if binop == <uint16_t>OP_Power:
            return OP_SetPowerPointed
        return -1
    if binop == <uint16_t>OP_Add:
        return OP_SetAddShifted
    if binop == <uint16_t>OP_Subtract:
        return OP_SetSubtractShifted
    if binop == <uint16_t>OP_Multiply:
        return OP_SetMultiplyShifted
    if binop == <uint16_t>OP_Divide:
        return OP_SetDivideShifted
    if binop == <uint16_t>OP_Mod:
        return OP_SetModShifted
    if binop == <uint16_t>OP_Rem:
        return OP_SetRemShifted
    if binop == <uint16_t>OP_Power:
        return OP_SetPowerShifted
    return -1


cdef inline bint _is_one(Func f, int32_t vid) noexcept nogil:
    return f.instrs[vid].op == <uint16_t>OPX_CONST and f.consts[f.instrs[vid].aux] == 1.0


cdef bint _no_effect_between(Func f, int32_t lo, int32_t hi) noexcept nogil:
    # No FLAG_SIDE_EFFECT instr strictly between linear indices lo and hi (same
    # block; pinned/effectful instrs keep program order, so the linear scan is the
    # program-order scan -- mirrors treeify's pinned-read fold guard).
    cdef int32_t j
    for j in range(lo + 1, hi):
        if f.instrs[j].flags & FLAG_SIDE_EFFECT:
            return False
    return True


def _fuse_ptr_rmw(Func f):
    cdef int32_t n = f.n_instrs
    cdef int32_t i, op
    cdef bint present = False
    for i in range(n):
        op = f.instrs[i].op
        if (op == <uint16_t>OP_SetPointed or op == <uint16_t>OP_SetShifted) and (
            f.instrs[i].flags & FLAG_STMT_ROOT
        ):
            present = True
            break
    if not present:
        return False

    cdef int32_t b, tv, astart, nargs, k, a, pid, ivv
    uc = [0] * n
    for i in range(n):
        op = f.instrs[i].op
        astart = f.instrs[i].arg_start
        nargs = f.instrs[i].nargs
        for k in range(nargs):
            a = <int32_t>f.args[astart + k]
            uc[a] = <int32_t>uc[a] + 1
        if op == OPX_GET or op == OPX_SET:
            pid = f.instrs[i].aux
            if f.places[pid].kind == PLACE_DYNAMIC_BLOCK:
                a = f.places[pid].block_ref
                uc[a] = <int32_t>uc[a] + 1
            ivv = f.places[pid].index_val
            if ivv >= 0:
                uc[ivv] = <int32_t>uc[ivv] + 1
    for b in range(f.n_blocks):
        tv = f.blocks[b].test_val
        if tv >= 0:
            uc[tv] = <int32_t>uc[tv] + 1

    cdef bint changed = False
    for i in range(n):
        op = f.instrs[i].op
        if not (f.instrs[i].flags & FLAG_STMT_ROOT):
            continue
        if op == <uint16_t>OP_SetPointed:
            if _try_fuse_ptr(f, i, uc, 3, <uint16_t>OP_GetPointed, False):
                changed = True
        elif op == <uint16_t>OP_SetShifted:
            if _try_fuse_ptr(f, i, uc, 4, <uint16_t>OP_GetShifted, True):
                changed = True
    return changed


cdef bint _try_fuse_ptr(Func f, int32_t i, list uc, int32_t naddr, uint16_t get_op, bint shifted) except -1:
    cdef int32_t astart = f.instrs[i].arg_start
    if f.instrs[i].nargs != naddr + 1:
        return False
    cdef int32_t vid = <int32_t>f.args[astart + naddr]  # value operand (the binop)
    if <int32_t>uc[vid] != 1 or f.instrs[vid].nargs != 2:
        return False
    cdef uint16_t vop = f.instrs[vid].op
    cdef int32_t fused = _fused_ptr_op(vop, shifted)
    if fused < 0:
        return False
    cdef int32_t g = <int32_t>f.args[f.instrs[vid].arg_start]
    cdef int32_t w = <int32_t>f.args[f.instrs[vid].arg_start + 1]
    # args[0] of the binop must be a single-use Get{Pointed,Shifted} whose address
    # value-ids (GVN'd) equal the store's address value-ids. Single-use on ``g``
    # also guarantees ``w`` cannot reference it (evaluation-order guard for free).
    if f.instrs[g].op != get_op or f.instrs[g].nargs != naddr or <int32_t>uc[g] != 1:
        return False
    cdef int32_t gstart = f.instrs[g].arg_start
    cdef int32_t k
    for k in range(naddr):
        if <int32_t>f.args[astart + k] != <int32_t>f.args[gstart + k]:
            return False
    # The read must be immediately consumed: same block, no effect between it and
    # the store (pinned-read guard, mirroring treeify).
    if f.instrs[g].block != f.instrs[i].block:
        return False
    if not _no_effect_between(f, g, i):
        return False
    cdef int32_t inc_op, dec_op
    if not shifted:
        inc_op = OP_IncrementPostPointed
        dec_op = OP_DecrementPostPointed
    else:
        inc_op = OP_IncrementPostShifted
        dec_op = OP_DecrementPostShifted
    if vop == <uint16_t>OP_Add and _is_one(f, w):
        f.instrs[i].op = <uint16_t>inc_op
        f.instrs[i].nargs = <int16_t>naddr
    elif vop == <uint16_t>OP_Subtract and _is_one(f, w):
        f.instrs[i].op = <uint16_t>dec_op
        f.instrs[i].nargs = <int16_t>naddr
    else:
        f.instrs[i].op = <uint16_t>fused
        f.args[astart + naddr] = <uint32_t>w  # replace the binop operand with w
        # nargs stays naddr + 1
    return True


def _midend_pass(Func func):
    f1, c1 = _run_sccp(func)
    _, c2 = _run_gvn_inplace(<Func>f1)
    cb = _canon_branch_not(<Func>f1)
    cf = _fuse_ptr_rmw(<Func>f1)
    # DCE last: reaps the orphaned GetPointed/BinOp and the freed Not from the
    # passes above.
    f2, c3 = _run_dce(<Func>f1)
    return (f2, c1 or c2 or c3 or cf or cb)


cdef Func midend_round(Func func, bint allow_repeat):
    res = _midend_pass(func)
    cdef Func cur = <Func>res[0]
    cdef bint ch = <bint>res[1]
    if allow_repeat and ch:
        res = _midend_pass(cur)
        cur = <Func>res[0]
    return cur


cdef Func midend_standard(Func func):
    # Standard (-O2) mid-end round: core (SCCP -> GVN -> DCE) -> LICM ->
    # rewrite_switch, then repeat the core ONCE if the core, LICM, or
    # rewrite_switch changed anything. LICM and rewrite_switch themselves run once.
    res = _midend_pass(func)
    cdef Func cur = <Func>res[0]
    cdef bint ch = <bint>res[1]
    lres = _run_licm(cur)
    cur = <Func>lres[0]
    cdef bint lch = <bint>lres[1]
    rres = _run_rewrite_switch(cur)
    cur = <Func>rres[0]
    cdef bint rch = <bint>rres[1]
    if ch or lch or rch:
        res = _midend_pass(cur)
        cur = <Func>res[0]
    return cur


# --------------------------------------------------------------------------
# Debug-phase registration + Python-callable test/debug entry points.
# --------------------------------------------------------------------------

def _phase_sccp(func):
    return sccp(<Func>func)


def _phase_gvn(func):
    return gvn(<Func>func)


def _phase_dce(func):
    return dce(<Func>func)


def _phase_midend(func):
    return midend_round(<Func>func, True)


def _phase_licm(func):
    return licm(<Func>func)


def _phase_rewrite_switch(func):
    return rewrite_switch(<Func>func)


def _phase_midend_standard(func):
    return midend_standard(<Func>func)


register_phase("sccp", _phase_sccp)
register_phase("gvn", _phase_gvn)
register_phase("dce", _phase_dce)
register_phase("midend", _phase_midend)
register_phase("licm", _phase_licm)
register_phase("rewrite_switch", _phase_rewrite_switch)
register_phase("midend_standard", _phase_midend_standard)


def run_midend(entry, mode=None, callback=None, allow_repeat=False):
    """marshal_in -> cfg_cleanup -> build_ssa -> midend_round -> out_of_ssa -> export.

    Runs the fast (``midend_round``) mid-end end-to-end and exports the result.
    This debug/inspection entry point uses the naive ``out_of_ssa``; the
    production pipeline lowers via ``lower_from_ssa`` (lower.pyx) instead.
    """
    cdef Func func = cfg_cleanup(<Func>marshal_in(entry, mode, callback), False)
    cdef Func ssa = build_ssa(func)
    cdef Func opt = midend_round(ssa, <bint>allow_repeat)
    cdef Func lowered = out_of_ssa(opt)
    return to_basic_blocks(lowered)


def run_midend_standard(entry, mode=None, callback=None):
    """marshal_in -> cfg_cleanup -> build_ssa -> midend_standard -> out_of_ssa -> export.

    Runs the standard (-O2) mid-end (core SCCP/GVN/DCE round + LICM +
    rewrite_switch) end-to-end and exports the result. This debug/inspection entry
    point uses the naive ``out_of_ssa``; the production pipeline lowers via
    ``lower_from_ssa`` (lower.pyx) instead.
    """
    cdef Func func = cfg_cleanup(<Func>marshal_in(entry, mode, callback), False)
    cdef Func ssa = build_ssa(func)
    cdef Func opt = midend_standard(ssa)
    cdef Func lowered = out_of_ssa(opt)
    return to_basic_blocks(lowered)


# Importing driver here guarantees the debug-phase registry is complete no matter
# which of midend/driver is imported first (they mutually register phases; driver
# cimports midend so this only creates a benign runtime import edge). Without it,
# importing midend directly would pre-empt debug_run's lazy driver import and hide
# the cfg_cleanup/ssa/unssa phases.
from sonolus.backend._opt import driver as _driver  # noqa: F401, E402
