# cython: language_level=3
"""Arena IR implementation: interning, marshal in/out, verify, debug entry.

See ir.pxd for the data layout and ownership rules.
"""

from libc.stdint cimport INT32_MAX, SIZE_MAX, int16_t, int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc, realloc
from libc.string cimport memcpy
from libc.math cimport isinf, isnan

from sonolus.backend._opt._ops_gen cimport (
    OPX_CONST,
    OPX_GET,
    OPX_PHI,
    OPX_SET,
    OPX_UNDEF,
    OP_Add,
    OP_Subtract,
    OP_Multiply,
    OP_Divide,
    OP_Power,
    OP_Mod,
    OP_Rem,
    OP_Set,
    OP_SetShifted,
    OP_SetAdd,
    OP_SetAddShifted,
    OP_SetSubtract,
    OP_SetSubtractShifted,
    OP_SetMultiply,
    OP_SetMultiplyShifted,
    OP_SetDivide,
    OP_SetDivideShifted,
    OP_SetMod,
    OP_SetModShifted,
    OP_SetRem,
    OP_SetRemShifted,
    OP_SetPower,
    OP_SetPowerShifted,
    OP_IncrementPost,
    OP_IncrementPostShifted,
    OP_DecrementPost,
    OP_DecrementPostShifted,
    OP_RUNTIME_COUNT,
    OP_TABLE_SIZE,
    SONOLUS_OP_CONTROL_FLOW,
    SONOLUS_OP_NAMES,
    SONOLUS_OP_PURE,
    SONOLUS_OP_SIDE_EFFECTS,
)
from sonolus.backend._opt._khash cimport (
    khint_t,
    kh_destroy_i64i32,
    kh_get_i64i32,
    kh_init_i64i32,
    kh_put_i64i32,
)

from sonolus.backend.ir import IRConst, IRGet, IRInstr, IRPureInstr, IRSet
from sonolus.backend.ops import Op as _Op
from sonolus.backend.place import BlockPlace, SSAPlace, TempBlock
from sonolus.backend.blocks import BlockData
from sonolus.backend.optimize.flow import (
    BasicBlock,
    FlowEdge,
    traverse_cfg_reverse_postorder,
)

cdef extern from "Python.h":
    int Py_EnterRecursiveCall(const char*)
    void Py_LeaveRecursiveCall()


# --------------------------------------------------------------------------
# Static op maps (Python side, built once from the same source of truth as the
# generated C table: ops.py declaration order). Used at the marshal boundary.
# --------------------------------------------------------------------------
_OPS = list(_Op)
_OP_TO_ID = {op: i for i, op in enumerate(_OPS)}
_ID_TO_OP = _OPS

# Blocks the real runtime treats as runtime-constant: a constant-index read of
# one (when not writable in this callback) is constant-folded to a single push
# during bytecode compilation. Exposed as a module-level constant so downstream
# code (e.g. tools/metrics.py, tests) can use it as the single source of truth.
# The per-place flag ``PLACE_RUNTIME_CONST`` records membership so nogil passes
# never touch names.
RUNTIME_CONSTANT_BLOCKS = frozenset({
    "RuntimeEnvironment",
    "RuntimeUI",
    "RuntimeUIConfiguration",
    "LevelData",
    "LevelOption",
    "LevelBucket",
    "LevelScore",
    "LevelLife",
    "EngineRom",
    "ArchetypeLife",
    "ArchetypeScore",
    "RuntimeCanvas",
    "PreviewData",
    "PreviewOption",
    "TutorialData",
})

# Bound recursive walks over imported expressions, with headroom for
# reimporting a lowered tree inside its enclosing statement.
cdef int32_t _MAX_IMPORT_DEPTH = 1500

# Canonical quiet-NaN used so all NaN constants intern to one id.
cdef uint64_t _CANON_NAN_BITS = <uint64_t>0x7FF8000000000000
cdef double _CANON_NAN = 0.0


cdef bint left_fold_op(uint16_t op) noexcept nogil:
    return op in (OP_Add, OP_Subtract, OP_Multiply, OP_Divide, OP_Power, OP_Mod, OP_Rem)


cdef int32_t shifted_store_op(uint16_t op) noexcept nogil:
    if op == <uint16_t>OP_Set:
        return OP_SetShifted
    if op == <uint16_t>OP_SetAdd:
        return OP_SetAddShifted
    if op == <uint16_t>OP_SetSubtract:
        return OP_SetSubtractShifted
    if op == <uint16_t>OP_SetMultiply:
        return OP_SetMultiplyShifted
    if op == <uint16_t>OP_SetDivide:
        return OP_SetDivideShifted
    if op == <uint16_t>OP_SetMod:
        return OP_SetModShifted
    if op == <uint16_t>OP_SetRem:
        return OP_SetRemShifted
    if op == <uint16_t>OP_SetPower:
        return OP_SetPowerShifted
    if op == <uint16_t>OP_IncrementPost:
        return OP_IncrementPostShifted
    if op == <uint16_t>OP_DecrementPost:
        return OP_DecrementPostShifted
    return -1


cdef double _bits_to_double(uint64_t b) noexcept nogil:
    # memcpy-based type punning (defined behavior; compiles to a single move).
    cdef double result
    memcpy(&result, &b, sizeof(result))
    return result


cdef inline bint _op_pure_c(uint16_t op) noexcept nogil:
    # Reads the generated static const table with no GIL -- callable from nogil
    # pass regions.
    return SONOLUS_OP_PURE[op] != 0


_CANON_NAN = _bits_to_double(_CANON_NAN_BITS)


cdef int32_t _next_capacity(int32_t cap, int64_t need, size_t elemsize) except -1:
    # Widen before doubling. Even a representable request can round up past INT32_MAX.
    cdef int64_t newcap = cap if cap > 0 else 8
    if need > INT32_MAX:
        raise MemoryError()
    while newcap < need:
        newcap *= 2
    if newcap > INT32_MAX or <uint64_t>newcap > SIZE_MAX // elemsize:
        raise MemoryError()
    return <int32_t>newcap


cdef void* _allocate(int64_t count, size_t item_size) except NULL:
    if count < 0 or count > INT32_MAX or <uint64_t>count > SIZE_MAX // item_size:
        raise MemoryError()
    cdef void* p = malloc((<size_t>count if count else 1) * item_size)
    if p == NULL:
        raise MemoryError()
    return p


cdef void* _grow(void* buf, int32_t* cap, int64_t need, size_t elemsize) except NULL:
    """Grow a buffer to hold at least ``need`` elements, doubling capacity."""
    cdef int32_t newcap
    cdef void* p
    if need <= cap[0]:
        return buf
    newcap = _next_capacity(cap[0], need, elemsize)
    p = realloc(buf, <size_t>newcap * elemsize)
    if p == NULL:
        raise MemoryError()
    cap[0] = newcap
    return p


def _edge_sort_key(edge):
    # Deterministic edge order; avoids comparing None with numbers and avoids
    # comparing None with None (parallel default edges).
    if edge.cond is None:
        return (1, 0.0)
    return (0, float(edge.cond))


# CFG traversal compares Python conditions directly; edge marshalling compares floats.
# Float conversion can map distinct integer conditions to the same sort key.
def _context_traversal_sort_key(item):
    cond = item[0]
    return (cond is None, cond)


def _context_emit_sort_key(item):
    cond = item[0]
    if cond is None:
        return (1, 0.0)
    return (0, float(cond))


cdef object _ordered_context_edges(object context, object sort_key):
    outgoing = context.outgoing
    if len(outgoing) <= 1:
        return outgoing.items()
    return sorted(outgoing.items(), key=sort_key)


cdef list _context_reverse_postorder(object entry):
    """Return Contexts in the order produced by traverse_cfg_reverse_postorder on their CFG."""
    cdef list postorder = []
    cdef set visited = {entry}
    cdef list stack = [(entry, iter(_ordered_context_edges(entry, _context_traversal_sort_key)))]
    cdef object node, edges, target
    cdef bint descended
    while stack:
        node, edges = stack[len(stack) - 1]
        descended = False
        for _, target in edges:
            if target in visited:
                continue
            visited.add(target)
            if target.outgoing:
                stack.append((target, iter(_ordered_context_edges(target, _context_traversal_sort_key))))
                descended = True
                break
            postorder.append(target)
        if not descended:
            postorder.append(node)
            stack.pop()
    postorder.reverse()
    return postorder


cdef list _reachable_contexts(object entry):
    cdef list result = []
    cdef list pending = [entry]
    cdef set visited = set()
    cdef object context
    while pending:
        context = pending.pop()
        if context in visited:
            continue
        visited.add(context)
        result.append(context)
        pending.extend(context.outgoing.values())
    return result


cdef list _incoming_sources(Func f):
    # Phi operands are ordered by incoming edge id, including parallel edges.
    cdef list incoming = [[] for _ in range(f.n_blocks)]
    cdef int32_t e
    for e in range(f.n_edges):
        if not (0 <= f.edges[e].src < f.n_blocks and 0 <= f.edges[e].dst < f.n_blocks):
            raise AssertionError(f"edge {e}: block id out of range")
        incoming[f.edges[e].dst].append(f.edges[e].src)
    return incoming


cdef void _verify_phi(Func f, int32_t i, list sources, object dominates) except *:
    cdef int32_t astart = f.instrs[i].arg_start
    cdef int32_t nargs = f.instrs[i].nargs
    cdef int32_t k, a, src
    assert len(sources) == nargs, f"instr {i}: phi arity != incoming edges"
    # Parallel edges from the same predecessor must agree on the value
    # at its exit. Out-of-SSA picks just one of the edges.
    vid_per_src = {}
    for k in range(nargs):
        a = <int32_t>f.args[astart + k]
        assert 0 <= a < f.n_instrs, f"instr {i}: phi operand {a} out of range"
        src = sources[k]
        assert dominates(f.instrs[a].block, src), (
            f"instr {i}: phi operand {a} does not dominate predecessor exit"
        )
        if src in vid_per_src:
            assert vid_per_src[src] == a, (
                f"instr {i}: parallel edges from predecessor {src} carry unequal phi operands"
            )
        else:
            vid_per_src[src] = a


cdef class Func:
    """One per-callback arena. See ir.pxd for the field contract."""

    def __cinit__(self):
        self.instrs = NULL
        self.n_instrs = 0
        self.cap_instrs = 0
        self.args = NULL
        self.n_args = 0
        self.cap_args = 0
        self.blocks = NULL
        self.n_blocks = 0
        self.cap_blocks = 0
        self.edges = NULL
        self.n_edges = 0
        self.cap_edges = 0
        self.consts = NULL
        self.n_consts = 0
        self.cap_consts = 0
        self.places = NULL
        self.n_places = 0
        self.cap_places = 0
        self.temps = NULL
        self.n_temps = 0
        self.cap_temps = 0
        self.entry_block = 0
        self.is_ssa = False
        self.undef_val = -1
        self.names = []
        self._const_intern = kh_init_i64i32()
        if self._const_intern == NULL:
            raise MemoryError()
        self.blocks_type = None
        self.callback = None
        self._block_enum_by_id = {}
        self._block_map = {}
        self._rtc_memo = {}

    def __dealloc__(self):
        free(self.instrs)
        free(self.args)
        free(self.blocks)
        free(self.edges)
        free(self.consts)
        free(self.places)
        free(self.temps)
        kh_destroy_i64i32(self._const_intern)  # NULL-safe

    # -- growable-buffer allocation helpers --------------------------------

    cdef int32_t _alloc_instr(self) except -1:
        self.instrs = <Instr*>_grow(<void*>self.instrs, &self.cap_instrs, <int64_t>self.n_instrs + 1, sizeof(Instr))
        cdef int32_t i = self.n_instrs
        self.n_instrs += 1
        return i

    cdef int32_t _emit(self, uint16_t op, uint8_t flags, int32_t block, int32_t aux, list arg_vids) except -1:
        cdef Py_ssize_t arg_count = len(arg_vids)
        cdef int32_t nargs
        cdef int32_t astart = self.n_args
        cdef int32_t k
        if arg_count > 32767:
            raise ValueError(
                f"instruction operand count {arg_count} exceeds the int16 limit (32767); "
                f"the arena stores nargs as int16"
            )
        nargs = <int32_t>arg_count
        if self.n_args > 2147483647 - nargs:
            raise OverflowError("instruction operand arena exceeds the int32 index limit")
        if nargs:
            self.args = <uint32_t*>_grow(
                <void*>self.args, &self.cap_args, self.n_args + nargs, sizeof(uint32_t)
            )
        for k in range(nargs):
            self.args[self.n_args] = <uint32_t>(<int32_t>arg_vids[k])
            self.n_args += 1
        cdef int32_t iid = self._alloc_instr()
        self.instrs[iid].op = op
        self.instrs[iid].flags = flags
        self.instrs[iid].block = block
        self.instrs[iid].arg_start = astart
        self.instrs[iid].nargs = <int16_t>nargs
        self.instrs[iid].aux = aux
        return iid

    cdef int32_t _add_temp(self, object name, int32_t size) except -1:
        cdef int32_t tid = self.n_temps
        self.temps = <TempInfo*>_grow(self.temps, &self.cap_temps, <int64_t>tid + 1, sizeof(TempInfo))
        self.temps[tid].name_id = len(self.names)
        self.temps[tid].size = size
        self.names.append(name)
        self.n_temps += 1
        return tid

    cdef int32_t _add_place(self, uint8_t kind, uint8_t flags, int32_t block_ref,
                            int32_t index_val, int32_t offset) except -1:
        cdef int32_t pid = self.n_places
        self.places = <PlaceInfo*>_grow(self.places, &self.cap_places, <int64_t>pid + 1, sizeof(PlaceInfo))
        self.places[pid].kind = kind
        self.places[pid].flags = flags
        self.places[pid].block_ref = block_ref
        self.places[pid].index_val = index_val
        self.places[pid].offset = offset
        self.n_places += 1
        return pid

    # -- interning ---------------------------------------------------------

    cdef int32_t _intern_const(self, double d) except -1:
        cdef uint64_t bits
        if isnan(d):
            d = _CANON_NAN
            bits = _CANON_NAN_BITS
        else:
            memcpy(&bits, &d, sizeof(bits))
        cdef khint_t it = kh_get_i64i32(self._const_intern, bits)
        if it != self._const_intern.n_buckets:  # present (n_buckets == kh_end)
            return self._const_intern.vals[it]
        cdef int32_t cid = self.n_consts
        self.consts = <double*>_grow(<void*>self.consts, &self.cap_consts, <int64_t>self.n_consts + 1, sizeof(double))
        self.consts[cid] = d
        self.n_consts += 1
        cdef int ret
        it = kh_put_i64i32(self._const_intern, bits, &ret)
        if ret < 0:
            raise MemoryError()
        self._const_intern.vals[it] = cid
        return cid

    cdef int _allocate_graph(self, int64_t blocks, int64_t edge_capacity) except -1:
        if self.blocks != NULL or self.edges != NULL:
            raise RuntimeError("Graph buffers already allocated")
        self.blocks = <BlockInfo*>_allocate(blocks, sizeof(BlockInfo))
        self.n_blocks = self.cap_blocks = <int32_t>blocks
        self.edges = <Edge*>_allocate(edge_capacity, sizeof(Edge))
        self.cap_edges = <int32_t>edge_capacity
        return 0

    cdef int _allocate_values(self, int64_t instrs, int64_t arg_capacity) except -1:
        if self.instrs != NULL or self.args != NULL:
            raise RuntimeError("Value buffers already allocated")
        self.instrs = <Instr*>_allocate(instrs, sizeof(Instr))
        self.n_instrs = self.cap_instrs = <int32_t>instrs
        self.args = <uint32_t*>_allocate(arg_capacity, sizeof(uint32_t))
        self.cap_args = <int32_t>arg_capacity
        return 0

    cdef int _copy_pools(self, Func src, bint copy_temps) except -1:
        # New arenas preserve constant ids. Lowering and out_of_ssa plan their own
        # temporaries before copying, so leave those names and ids alone.
        if self.consts != NULL or (copy_temps and self.temps != NULL):
            raise RuntimeError("Cannot copy over an existing arena pool")
        if src.n_consts > 0:
            self.consts = <double*>_allocate(src.n_consts, sizeof(double))
            memcpy(self.consts, src.consts, <size_t>src.n_consts * sizeof(double))
            self.n_consts = self.cap_consts = src.n_consts
            self._rebuild_const_intern()
        if copy_temps:
            if src.n_temps > 0:
                self.temps = <TempInfo*>_allocate(src.n_temps, sizeof(TempInfo))
                memcpy(self.temps, src.temps, <size_t>src.n_temps * sizeof(TempInfo))
                self.n_temps = self.cap_temps = src.n_temps
            self.names = list(src.names)
        self._block_enum_by_id = dict(src._block_enum_by_id)
        self.blocks_type = src.blocks_type
        self.callback = src.callback
        self._block_map = dict(src._block_map)
        return 0

    cdef int _rebuild_const_intern(self) except -1:
        # Rebuild the bit-pattern -> const-id map from the (already-populated)
        # consts pool. Used when a pass clones a Func's const pool 1:1: ids are
        # preserved, so the map is exactly {bits(consts[i]): i} and can be
        # reconstructed from the pool without iterating the source map (khash has
        # no copy, and iteration order is unspecified anyway).
        cdef int32_t cid
        cdef uint64_t bits
        cdef int ret
        cdef khint_t it
        for cid in range(self.n_consts):
            memcpy(&bits, &self.consts[cid], sizeof(bits))
            it = kh_put_i64i32(self._const_intern, bits, &ret)
            if ret < 0:
                raise MemoryError()
            self._const_intern.vals[it] = cid
        return 0

    cdef int32_t _intern_temp(self, object temp) except -1:
        if temp.size < 0:
            raise ValueError(f"TempBlock {temp.name!r} has negative size {temp.size}")
        key = (temp.name, temp.size)
        cached = self._temp_intern.get(key)
        if cached is not None:
            return <int32_t>cached
        cdef int32_t tid = self._add_temp(temp.name, <int32_t>temp.size)
        self._temp_intern[key] = tid
        return tid

    cdef bint _writable_for_block(self, object member) except -1:
        # member: a resolved BlockData (has .writable) or None (unresolved/dynamic).
        if member is None:
            return True
        if self.callback is None:
            return False
        return self.callback in member.writable

    cdef int32_t _folded_block_flags(self, int32_t block_id_int, bint const_index) except -1:
        # Flags for a PLACE_REAL_BLOCK a pass folds out of a PLACE_DYNAMIC_BLOCK. Mirrors the raw-int
        # arm of _intern_place below, so a folded id gets the bits the frontend writing that id
        # directly would have produced: without them the fused pipeline ships a tree that exporting
        # the same CFG and re-marshalling it does not reproduce. Display stays a raw int there, so
        # no PLACE_BLOCK_IS_ENUM here either.
        cdef int32_t flags = 0
        resolved_member = None
        if self.blocks_type is not None:
            resolved_member = self._block_map.get(block_id_int)
        if self._writable_for_block(resolved_member):
            flags |= PLACE_WRITABLE
        if (
            const_index
            and not (flags & PLACE_WRITABLE)
            and resolved_member is not None
            and getattr(resolved_member, "name", None) in RUNTIME_CONSTANT_BLOCKS
        ):
            flags |= PLACE_RUNTIME_CONST
        return flags

    cdef int32_t _baked_index_flags(self, int32_t block_ref, int32_t flags) except -1:
        # Flags for a PLACE_REAL_BLOCK place a pass has just baked a constant index into. Only
        # PLACE_RUNTIME_CONST can turn on: neither writability nor the enum-display bit depends on
        # the index. Deriving all three from the block id the way _folded_block_flags does would be
        # wrong here, because this place came from _intern_place below rather than from a fold: it
        # keeps its enum spelling, and with no mode to resolve against it reads an enum member's
        # writability where _folded_block_flags can only assume the worst. Resolving the member the
        # way _intern_place did is also what makes a re-marshal of the exported CFG, which folds the
        # same index at marshal-in, agree.
        if flags & PLACE_WRITABLE:
            return flags
        resolved_member = None
        if flags & PLACE_BLOCK_IS_ENUM:
            resolved_member = self._block_enum_by_id.get(block_ref)
        elif self.blocks_type is not None:
            resolved_member = self._block_map.get(block_ref)
        if getattr(resolved_member, "name", None) in RUNTIME_CONSTANT_BLOCKS:
            flags |= PLACE_RUNTIME_CONST
        return flags

    cdef int32_t _intern_place(self, object place, int32_t block_id) except -1:
        if isinstance(place, SSAPlace):
            raise ValueError("SSA places are not valid marshal-in input (input must not be SSA)")
        if not isinstance(place, BlockPlace):
            raise ValueError(f"Unsupported place: {type(place).__name__}: {place!r}")

        block = place.block
        index = place.index
        py_offset = place.offset

        cdef uint8_t kind
        cdef uint8_t flags = 0
        cdef int32_t block_ref
        cdef int32_t block_id_int
        cdef int32_t index_val
        cdef int32_t off
        cdef object folded_off
        resolved_member = None

        if isinstance(block, TempBlock):
            # Most references are to the base of a scalar. An exact zero
            # index and offset need no folding or second temp lookup.
            if (block.size == 1 and type(index) is int and index == 0
                    and type(py_offset) is int and py_offset == 0):
                cached = self._scalar_places.get(block.name)
                if cached is not None:
                    return <int32_t>cached
            block_ref = self._intern_temp(block)
            if block.size == 0:
                kind = PLACE_TEMP_SIZE0
            elif block.size == 1:
                kind = PLACE_TEMP_SCALAR
            else:
                kind = PLACE_TEMP_ARRAY
            flags |= PLACE_WRITABLE
        elif isinstance(block, (BlockPlace, IRPureInstr, IRInstr, IRGet, IRSet)):
            # Pointer dereference: the block id is computed at runtime.
            block_ref = self._value_of(block, block_id)
            kind = PLACE_DYNAMIC_BLOCK
            flags |= PLACE_WRITABLE
        elif isinstance(block, (int, float)) and not isinstance(block, bool):
            kind = PLACE_REAL_BLOCK
            block_id_int = <int32_t>int(block)
            block_ref = block_id_int
            if isinstance(block, BlockData):
                if self.blocks_type is not None and type(block) is not self.blocks_type:
                    block_name = getattr(block, "name", None)
                    block_label = f"{type(block).__name__}.{block_name}" if block_name is not None else repr(block)
                    raise ValueError(f"Block {block_label} is not valid for {self.blocks_type.__name__}")
                resolved_member = block
                flags |= PLACE_BLOCK_IS_ENUM
                self._block_enum_by_id[block_id_int] = block
            else:
                # Raw int: resolve against the mode to recover its BlockData, which
                # drives both the writability flag below and the PLACE_RUNTIME_CONST
                # check further down; display stays a raw int.
                if self.blocks_type is not None:
                    resolved_member = self._block_map.get(block_id_int)
            if self._writable_for_block(resolved_member):
                flags |= PLACE_WRITABLE
        else:
            raise ValueError(f"Unsupported block value: {type(block).__name__}: {block!r}")

        # Index: fold a constant integer index into the offset; keep dynamic
        # indices as a value id. The fold sum is computed in unbounded Python ints
        # and range-checked once, so the int32 ``off`` store below can never
        # silently wrap (signed-overflow UB) nor raise a bare OverflowError on an
        # out-of-range constant index or base offset.
        if isinstance(index, bool):
            raise ValueError(f"Unsupported index: {index!r}")
        if isinstance(index, int):
            index_val = -1
            folded_off = py_offset + index
        elif isinstance(index, (IRConst, float)):
            v = index.value if isinstance(index, IRConst) else index
            if isinstance(v, int) and not isinstance(v, bool):
                index_val = -1
                folded_off = py_offset + v
            elif isinstance(v, float) and (not isinf(v)) and (not isnan(v)) and v.is_integer():
                index_val = -1
                folded_off = py_offset + int(v)
            else:
                index_val = self._value_of(index, block_id)
                folded_off = py_offset
        else:
            index_val = self._value_of(index, block_id)
            folded_off = py_offset

        if folded_off < -2147483648 or folded_off > 2147483647:
            raise ValueError(f"Constant memory offset {folded_off} is outside the int32 range")
        off = <int32_t>folded_off

        # Runtime-constant place flag: callback==None makes every resolved block
        # non-writable, so those paths mark it too.
        if (
            kind == PLACE_REAL_BLOCK
            and index_val == -1
            and not (flags & PLACE_WRITABLE)
            and resolved_member is not None
            and getattr(resolved_member, "name", None) in RUNTIME_CONSTANT_BLOCKS
        ):
            flags |= PLACE_RUNTIME_CONST

        # A folded scalar address must find the same place as a literal zero.
        cdef dict places
        if kind == PLACE_TEMP_SCALAR and index_val == -1 and off == 0:
            places = self._scalar_places
            key = block.name
        else:
            places = self._place_intern
            key = (kind, block_ref, index_val, off, flags)
        cached = places.get(key)
        if cached is not None:
            return <int32_t>cached
        cdef int32_t pid = self._add_place(kind, flags, block_ref, index_val, off)
        places[key] = pid
        return pid

    # -- statement / value expansion (marshal in) --------------------------

    cdef int32_t _value_of(self, object node, int32_t block_id) except -1:
        cdef int32_t pid, vid
        cdef int32_t depth = self._import_depth
        if depth >= _MAX_IMPORT_DEPTH:
            raise ValueError("Expression too deeply nested")
        if Py_EnterRecursiveCall(" while importing a Sonolus expression"):
            return -1
        self._import_depth += 1
        self._peak_depth = max(self._peak_depth, self._import_depth)
        try:
            if isinstance(node, IRConst):
                return self._emit_const(node.value, block_id)
            if isinstance(node, IRPureInstr):
                return self._emit_pure(node, block_id)
            if isinstance(node, IRInstr):
                return self._emit_impure(node, block_id)
            if isinstance(node, IRGet):
                pid = self._intern_place(node.place, block_id)
                return self._emit(OPX_GET, FLAG_PINNED, block_id, pid, [])
            if isinstance(node, IRSet):
                # An offset may introduce an Add beneath the store.
                self._import_depth += 1
                pid = self._intern_place(node.place, block_id)
                self._import_depth -= 1
                vid = self._value_of(node.value, block_id)
                return self._emit_store_value(pid, vid, block_id)
            if isinstance(node, BlockPlace):
                # Bare place used as a value (an index/block-position read).
                pid = self._intern_place(node, block_id)
                return self._emit(OPX_GET, FLAG_PINNED, block_id, pid, [])
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                return self._emit_const(node, block_id)
            raise ValueError(f"Unsupported IR value: {type(node).__name__}: {node!r}")
        finally:
            self._import_depth = depth
            Py_LeaveRecursiveCall()

    cdef int32_t _emit_store_value(self, int32_t pid, int32_t vid, int32_t block_id) except -1:
        cdef int32_t kind = self.places[pid].kind
        cdef int32_t block_ref = self.places[pid].block_ref
        cdef int32_t index_val = self.places[pid].index_val
        cdef int32_t offset = self.places[pid].offset
        cdef int32_t shape, index, astart
        cdef uint16_t op = OP_Set
        cdef list operands
        if kind == PLACE_REAL_BLOCK:
            operands = [self._emit_const(block_ref, block_id)]
        elif kind == PLACE_DYNAMIC_BLOCK:
            operands = [block_ref]
        else:
            raise ValueError("A store used as a value requires an allocated memory block")
        shape = self._shifted_place_kind(pid, self._rtc_memo)
        if shape:
            op = OP_SetShifted
            operands.append(self._emit_const(offset, block_id))
            if shape == 1:
                astart = self.instrs[index_val].arg_start
                operands.extend([<int32_t>self.args[astart], <int32_t>self.args[astart + 1]])
            else:
                operands.extend([index_val, self._emit_const(1, block_id)])
        else:
            if index_val < 0:
                index = self._emit_const(offset, block_id)
            elif offset == 0:
                index = index_val
            else:
                index = self._emit(OP_Add, FLAG_PURE, block_id, -1,
                                   [index_val, self._emit_const(offset, block_id)])
            operands.append(index)
        operands.append(vid)
        return self._emit(op, FLAG_SIDE_EFFECT | FLAG_PINNED, block_id, -1, operands)

    cdef int32_t _shifted_place_kind(self, int32_t pid, dict memo) except -1:
        cdef int32_t kind = self.places[pid].kind
        cdef int32_t index_val = self.places[pid].index_val
        cdef uint16_t op
        cdef bint multiply, offset
        if index_val < 0 or (kind != PLACE_REAL_BLOCK and kind != PLACE_DYNAMIC_BLOCK):
            return 0
        op = self.instrs[index_val].op
        multiply = op == <uint16_t>OP_Multiply and self.instrs[index_val].nargs == 2
        offset = self.places[pid].offset != 0 and op != <uint16_t>OP_Add
        if not multiply and not offset:
            return 0
        if self._is_runtime_constant(index_val, memo):
            return 0
        return 1 if multiply else 2

    cdef bint _is_runtime_constant(self, int32_t vid, dict memo) except -1:
        # Both address selection and arithmetic flattening rely on a complete
        # answer, including for trees deeper than the lowering budget.
        cached = memo.get(vid)
        if cached is not None:
            return <bint>cached
        cdef list pending = [(vid, False)]
        cdef int32_t current, child, k
        cdef uint16_t op
        cdef bint expanded, result
        while pending:
            current, expanded = pending.pop()
            if current in memo:
                continue
            op = self.instrs[current].op
            if op == OPX_CONST:
                memo[current] = True
            elif op == OPX_GET:
                memo[current] = (self.places[self.instrs[current].aux].flags & PLACE_RUNTIME_CONST) != 0
            elif op < OP_RUNTIME_COUNT and self.instrs[current].flags & FLAG_PURE:
                if expanded:
                    result = True
                    for k in range(self.instrs[current].nargs):
                        result = result and <bint>memo[<int32_t>self.args[self.instrs[current].arg_start + k]]
                    memo[current] = result
                else:
                    pending.append((current, True))
                    for k in range(self.instrs[current].nargs):
                        child = <int32_t>self.args[self.instrs[current].arg_start + k]
                        if child not in memo:
                            pending.append((child, False))
            else:
                memo[current] = False
        return <bint>memo[vid]

    cdef int32_t _flattenable_prefix(self, int32_t vid) noexcept:
        cdef uint16_t op = self.instrs[vid].op
        cdef int32_t start = self.instrs[vid].arg_start
        cdef int32_t count = self.instrs[vid].nargs
        cdef int32_t first
        if not left_fold_op(op) or count == 0:
            return -1
        first = self.args[start]
        if self.instrs[first].op != op or self.instrs[first].nargs == 0:
            return -1
        return first

    cdef bint _can_flatten_left(self, int32_t vid, dict memo) except -1:
        cdef int32_t first = self._flattenable_prefix(vid)
        cdef int32_t start = self.instrs[vid].arg_start
        cdef int32_t count = self.instrs[vid].nargs
        cdef int32_t k, child
        if first < 0:
            return False
        if not self._is_runtime_constant(first, memo):
            return True
        for k in range(1, count):
            child = self.args[start + k]
            if not self._is_runtime_constant(child, memo):
                return False
        return True

    cdef list _flattened_args(self, int32_t vid, dict memo):
        # Collect only the left spine. Each tail stays in evaluation order
        # and we never construct the overlapping prefixes.
        if not self._can_flatten_left(vid, memo):
            return None
        cdef list args = []
        cdef int32_t k, start
        while True:
            start = self.instrs[vid].arg_start
            for k in range(self.instrs[vid].nargs - 1, 0, -1):
                args.append(<int32_t>self.args[start + k])
            vid = self.args[start]
            if not self._can_flatten_left(vid, memo):
                break
        start = self.instrs[vid].arg_start
        for k in range(self.instrs[vid].nargs - 1, -1, -1):
            args.append(<int32_t>self.args[start + k])
        args.reverse()
        return args

    cdef int32_t _emit_const(self, object value, int32_t block_id) except -1:
        cdef uint8_t flags = FLAG_PURE
        if isinstance(value, int) and not isinstance(value, bool):
            flags |= FLAG_CONST_IS_INT
        cdef int32_t cid = self._intern_const(<double>float(value))
        return self._emit(OPX_CONST, flags, block_id, cid, [])

    cdef int32_t _emit_pure(self, object node, int32_t block_id) except -1:
        cdef int32_t op_id = _OP_TO_ID[node.op]
        args = node.args
        cdef Py_ssize_t n = len(args)
        cdef Py_ssize_t k
        cdef bint left_fold = left_fold_op(op_id)
        if not left_fold and n > 32767:
            # Check before recursively expanding the operands. In particular,
            # never narrow a Py_ssize_t length to int32 before rejecting it.
            raise ValueError(
                f"instruction operand count {n} exceeds the int16 limit (32767); "
                f"the arena stores nargs as int16"
            )
        if n > 2147483647:
            raise OverflowError("n-ary instruction operand sequence exceeds the int32 traversal limit")
        if left_fold and n > 2:
            return self._emit_left_fold(op_id, args, n, block_id)
        arg_vids = [self._value_of(args[k], block_id) for k in range(n)]
        return self._emit(<uint16_t>op_id, FLAG_PURE, block_id, -1, arg_vids)

    cdef int32_t _emit_left_fold(self, uint16_t op, object args, int32_t n, int32_t block) except -1:
        # Split off the runtime-constant prefix so the runtime can fold it as a unit.
        cdef int32_t previous = self._peak_depth
        cdef int32_t k, v, fold, prefix_depth
        cdef list run = []
        cdef bint constant = True, child_constant
        self._peak_depth = self._import_depth
        for k in range(n):
            prefix_depth = self._peak_depth
            v = self._value_of(args[k], block)
            child_constant = constant and self._is_runtime_constant(v, self._rtc_memo)
            if len(run) == 32767 or (len(run) >= 2 and constant and not child_constant):
                # Only the accumulated prefix gains another parent.
                if prefix_depth >= _MAX_IMPORT_DEPTH:
                    raise ValueError("Expression too deeply nested")
                self._peak_depth = max(self._peak_depth, prefix_depth + 1)
                fold = self._emit(op, FLAG_PURE, block, -1, run)
                run = [fold]
            run.append(v)
            constant = child_constant
        self._peak_depth = max(previous, self._peak_depth)
        return self._emit(op, FLAG_PURE, block, -1, run)

    cdef int32_t _emit_impure(self, object node, int32_t block_id) except -1:
        cdef int32_t op_id = _OP_TO_ID[node.op]
        arg_vids = [self._value_of(a, block_id) for a in node.args]
        cdef uint8_t flags = FLAG_PINNED
        if node.op.side_effects:
            flags |= FLAG_SIDE_EFFECT
        return self._emit(<uint16_t>op_id, flags, block_id, -1, arg_vids)

    cdef int _emit_stmt(self, object stmt, int32_t block_id) except -1:
        cdef int32_t vid, pid
        if isinstance(stmt, IRSet):
            # Static addresses have no evaluation effects. Keep their first-touch
            # order because temp numbering feeds the allocator.
            if (isinstance(stmt.place, BlockPlace)
                    and isinstance(stmt.place.block, (int, float, TempBlock))
                    and isinstance(stmt.place.index, (int, float, IRConst))):
                vid = self._value_of(stmt.value, block_id)
                pid = self._intern_place(stmt.place, block_id)
            else:
                pid = self._intern_place(stmt.place, block_id)
                vid = self._value_of(stmt.value, block_id)
            self._emit(OPX_SET, FLAG_SIDE_EFFECT | FLAG_PINNED | FLAG_STMT_ROOT, block_id, pid, [vid])
        elif isinstance(stmt, IRInstr):
            # Bare side-effecting statement.
            vid = self._value_of(stmt, block_id)
            self.instrs[vid].flags |= FLAG_STMT_ROOT
        else:
            raise ValueError(
                f"Unsupported statement: {type(stmt).__name__}: {stmt!r} "
                f"(expected IRSet or a bare side-effecting IRInstr)"
            )
        return 0

    cdef int _push_edge(self, int32_t src, int32_t dst, object cond) except -1:
        self.edges = <Edge*>_grow(<void*>self.edges, &self.cap_edges, <int64_t>self.n_edges + 1, sizeof(Edge))
        cdef int32_t ei = self.n_edges
        self.edges[ei].src = src
        self.edges[ei].dst = dst
        if cond is None:
            self.edges[ei].cond_kind = EDGE_COND_NONE
            self.edges[ei].cond_is_int = 0
            self.edges[ei].cond = 0.0
        else:
            self.edges[ei].cond_kind = EDGE_COND_VALUE
            self.edges[ei].cond_is_int = 1 if (isinstance(cond, int) and not isinstance(cond, bool)) else 0
            self.edges[ei].cond = <double>float(cond)
        self.n_edges += 1
        return 0

    cdef void _init_marshal(self, object mode, object callback) except *:
        self._scalar_places = {}
        self._temp_intern = {}
        self._place_intern = {}
        self.callback = callback
        if mode is not None:
            self.blocks_type = mode.blocks
            self._block_map = {int(m): m for m in self.blocks_type}
        else:
            self.blocks_type = None
            self._block_map = {}

    cdef void _finish_marshal(self):
        self._scalar_places = None
        self._temp_intern = None
        self._place_intern = None
        self._rtc_memo.clear()

    cdef int _marshal(self, object entry, object mode, object callback) except -1:
        self._init_marshal(mode, callback)

        rpo_blocks = list(traverse_cfg_reverse_postorder(entry))
        cdef Py_ssize_t nb = len(rpo_blocks)
        cdef int32_t i
        if nb == 0:
            raise ValueError("Empty CFG")
        self.blocks = <BlockInfo*>_grow(<void*>self.blocks, &self.cap_blocks, nb, sizeof(BlockInfo))
        self.n_blocks = <int32_t>nb
        self.entry_block = 0

        block_id = {b: i for i, b in enumerate(rpo_blocks)}

        cdef int32_t bid, tv, istart
        for bid in range(nb):
            pyb = rpo_blocks[bid]
            if pyb.phis:
                raise ValueError("block.phis must be empty on marshal-in (input is not SSA)")
            istart = self.n_instrs
            self.blocks[bid].instr_start = istart
            self.blocks[bid].phi_start = 0
            self.blocks[bid].phi_count = 0
            for stmt in pyb.statements:
                self._emit_stmt(stmt, bid)
            tv = self._value_of(pyb.test, bid)
            self.blocks[bid].test_val = tv
            self.blocks[bid].instr_count = self.n_instrs - istart
            self.blocks[bid].edge_start = self.n_edges
            for e in sorted(pyb.outgoing, key=_edge_sort_key):
                self._push_edge(bid, <int32_t>block_id[e.dst], e.cond)
            self.blocks[bid].edge_count = self.n_edges - self.blocks[bid].edge_start
        self._finish_marshal()
        return 0

    cdef int _marshal_context(self, object entry, object mode, object callback) except -1:
        self._init_marshal(mode, callback)

        rpo_contexts = _context_reverse_postorder(entry)
        cdef Py_ssize_t nb = len(rpo_contexts)
        cdef int32_t i
        if nb == 0:
            raise ValueError("Empty CFG")
        self.blocks = <BlockInfo*>_grow(<void*>self.blocks, &self.cap_blocks, nb, sizeof(BlockInfo))
        self.n_blocks = <int32_t>nb
        self.entry_block = 0

        context_id = {context: i for i, context in enumerate(rpo_contexts)}

        cdef int32_t bid, tv, istart
        for bid in range(nb):
            context = rpo_contexts[bid]
            istart = self.n_instrs
            self.blocks[bid].instr_start = istart
            self.blocks[bid].phi_start = 0
            self.blocks[bid].phi_count = 0
            for stmt in context.statements:
                self._emit_stmt(stmt, bid)
            tv = self._value_of(context.test, bid)
            self.blocks[bid].test_val = tv
            self.blocks[bid].instr_count = self.n_instrs - istart
            self.blocks[bid].edge_start = self.n_edges
            for condition, target in _ordered_context_edges(context, _context_emit_sort_key):
                self._push_edge(bid, <int32_t>context_id[target], condition)
            self.blocks[bid].edge_count = self.n_edges - self.blocks[bid].edge_start
        self._finish_marshal()
        return 0

    # -- marshal out -------------------------------------------------------

    cdef object _make_const(self, double d, bint is_int):
        cdef object pyd = d
        if is_int and (not isinf(d)) and (not isnan(d)) and pyd.is_integer():
            return IRConst(int(pyd))
        return IRConst(pyd)

    cdef object _export_place(self, int32_t pid, dict names):
        cdef uint8_t kind = self.places[pid].kind
        cdef uint8_t flags = self.places[pid].flags
        cdef int32_t block_ref = self.places[pid].block_ref
        cdef int32_t index_val = self.places[pid].index_val
        cdef int32_t offset = self.places[pid].offset
        if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
            block_obj = TempBlock(names[block_ref], self.temps[block_ref].size)
        elif kind == PLACE_REAL_BLOCK:
            if flags & PLACE_BLOCK_IS_ENUM:
                block_obj = self._block_enum_by_id[block_ref]
            else:
                block_obj = block_ref
        elif kind == PLACE_DYNAMIC_BLOCK:
            block_obj = self._export_value(block_ref, names, True)
        else:
            raise AssertionError("Bad place kind")
        if index_val < 0:
            return BlockPlace(block_obj, offset, 0)
        index_obj = self._export_value(index_val, names, True)
        return BlockPlace(block_obj, index_obj, offset)

    cdef tuple _export_place_components(self, int32_t pid, dict names):
        # Split an interned place into (block_expr, index_expr) IR VALUES, mirroring
        # emit._place_components, for exporting place-based
        # stores used as values and fused RMW ops as runtime IRInstrs. A real block
        # is exported as an int const (not its enum member) so export is round-trip
        # idempotent -- re-marshalling collapses the enum to its int id anyway, and
        # emission uses the int block id regardless. Fused ops only ever carry
        # allocated (real / dynamic) places (fuse_rmw runs post-allocation).
        cdef uint8_t kind = self.places[pid].kind
        cdef int32_t block_ref = self.places[pid].block_ref
        cdef int32_t index_val = self.places[pid].index_val
        cdef int32_t offset = self.places[pid].offset
        cdef object block_obj, index_obj
        if kind == PLACE_REAL_BLOCK:
            block_obj = self._make_const(<double>block_ref, True)
        elif kind == PLACE_DYNAMIC_BLOCK:
            block_obj = self._export_value(block_ref, names, False)
        else:
            raise AssertionError(
                f"fused RMW place kind {kind} is not allocated (temps must be lowered first)"
            )
        if index_val < 0:
            index_obj = self._make_const(<double>offset, True)
        elif offset == 0:
            index_obj = self._export_value(index_val, names, False)
        else:
            index_obj = IRPureInstr(
                _Op.Add, [self._export_value(index_val, names, False), self._make_const(<double>offset, True)]
            )
        return (block_obj, index_obj)

    cdef object _export_value(self, int32_t vid, dict names, bint as_read_place):
        cdef uint16_t op = self.instrs[vid].op
        cdef int32_t astart, k, nargs
        if op == OPX_CONST:
            return self._make_const(self.consts[self.instrs[vid].aux], self.instrs[vid].flags & FLAG_CONST_IS_INT)
        if op == OPX_GET:
            place_obj = self._export_place(self.instrs[vid].aux, names)
            if as_read_place:
                return place_obj
            return IRGet(place_obj)
        if op == OPX_SET:
            return self._export_fused_rmw(vid, OP_Set, names)
        if op < OP_RUNTIME_COUNT and self.instrs[vid].aux >= 0:
            return self._export_fused_rmw(vid, op, names)
        op_member = _ID_TO_OP[op]
        astart = self.instrs[vid].arg_start
        nargs = self.instrs[vid].nargs
        arg_objs = [self._export_value(<int32_t>self.args[astart + k], names, False) for k in range(nargs)]
        if op_member.pure:
            return IRPureInstr(op_member, arg_objs)
        return IRInstr(op_member, arg_objs)

    cdef object _export_stmt(self, int32_t i, dict names):
        cdef uint16_t op = self.instrs[i].op
        if op == OPX_SET:
            place_obj = self._export_place(self.instrs[i].aux, names)
            value = self._export_value(<int32_t>self.args[self.instrs[i].arg_start], names, False)
            return IRSet(place_obj, value)
        # A runtime op carrying a place id (aux >= 0) is a place-based fused RMW op.
        if op < OP_RUNTIME_COUNT and self.instrs[i].aux >= 0:
            return self._export_fused_rmw(i, op, names)
        return self._export_value(i, names, False)

    cdef object _export_fused_rmw(self, int32_t i, uint16_t op, dict names):
        cdef int32_t pid = self.instrs[i].aux
        cdef int32_t astart = self.instrs[i].arg_start
        cdef int32_t nargs = self.instrs[i].nargs
        cdef int32_t k, index_val, index_start
        cdef int32_t sop = shifted_store_op(op)
        cdef int32_t shape = self._shifted_place_kind(pid, self._rtc_memo) if sop >= 0 else 0
        if shape:
            if self.places[pid].kind == PLACE_REAL_BLOCK:
                block_obj = self._make_const(<double>self.places[pid].block_ref, True)
            else:
                block_obj = self._export_value(self.places[pid].block_ref, names, False)
            arg_objs = [block_obj, self._make_const(<double>self.places[pid].offset, True)]
            index_val = self.places[pid].index_val
            if shape == 1:
                index_start = self.instrs[index_val].arg_start
                arg_objs.extend([
                    self._export_value(<int32_t>self.args[index_start], names, False),
                    self._export_value(<int32_t>self.args[index_start + 1], names, False),
                ])
            else:
                arg_objs.extend([self._export_value(index_val, names, False), self._make_const(1, True)])
            op = <uint16_t>sop
        else:
            block_obj, index_obj = self._export_place_components(pid, names)
            arg_objs = [block_obj, index_obj]
        for k in range(nargs):
            arg_objs.append(self._export_value(<int32_t>self.args[astart + k], names, False))
        return IRInstr(_ID_TO_OP[op], arg_objs)

    cdef _assign_temp_names(self, dict names):
        cdef int32_t counter = 0
        cdef int32_t i, pid, kind, tid
        cdef uint16_t op
        for i in range(self.n_instrs):
            op = self.instrs[i].op
            if op == OPX_GET or op == OPX_SET:
                pid = self.instrs[i].aux
                kind = self.places[pid].kind
                if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
                    tid = self.places[pid].block_ref
                    if tid not in names:
                        names[tid] = f"v{counter}"
                        counter += 1

    def _export(self):
        self._rtc_memo.clear()
        if self.is_ssa:
            return self._export_ssa()
        cdef int32_t nb = self.n_blocks
        cdef int32_t bid, i, istart, icount, estart, ecount, tv
        cdef object cond
        py_blocks = [BasicBlock() for _ in range(nb)]
        names = {}
        self._assign_temp_names(names)

        for bid in range(nb):
            blk = py_blocks[bid]
            istart = self.blocks[bid].instr_start
            icount = self.blocks[bid].instr_count
            stmts = []
            for i in range(istart, istart + icount):
                if self.instrs[i].flags & FLAG_STMT_ROOT:
                    stmts.append(self._export_stmt(i, names))
            blk.statements = stmts
            tv = self.blocks[bid].test_val
            if tv >= 0:
                blk.test = self._export_value(tv, names, False)
            else:
                blk.test = IRConst(0)

        self._wire_edges(py_blocks)
        return py_blocks[self.entry_block]

    def _wire_edges(self, list py_blocks):
        cdef int32_t bid, i, estart, ecount
        cdef object cond
        for bid in range(self.n_blocks):
            estart = self.blocks[bid].edge_start
            ecount = self.blocks[bid].edge_count
            for i in range(estart, estart + ecount):
                if self.edges[i].cond_kind == EDGE_COND_VALUE:
                    if self.edges[i].cond_is_int:
                        cond = int(self.edges[i].cond)
                    else:
                        cond = float(self.edges[i].cond)
                else:
                    cond = None
                src_b = py_blocks[self.edges[i].src]
                dst_b = py_blocks[self.edges[i].dst]
                edge = FlowEdge(src_b, dst_b, cond)
                src_b.outgoing.add(edge)
                dst_b.incoming.add(edge)

    # ------------------------------------------------------------------
    # SSA-form export (inspection only; the ["cfg_cleanup","ssa"] debug path).
    #
    # Value-based SSA has cross-block value edges and per-edge phi operands that
    # the non-SSA BasicBlock IR cannot represent directly, so this fully
    # materializes every value (except inlined constants and the shared UNDEF)
    # as an ``SSAPlace`` and emits shallow three-address statements. It does NOT
    # round-trip through marshal_in (which rejects SSA); it exists so
    # ``cfg_to_text`` can render the SSA form. Out-of-SSA consumes the arena
    # directly, not this export.
    # ------------------------------------------------------------------

    def _export_ssa(self):
        cdef int32_t nb = self.n_blocks
        cdef int32_t bid, i, istart, icount, tv
        cdef uint16_t op

        py_blocks = [BasicBlock() for _ in range(nb)]

        incoming = _incoming_sources(self)

        # Assign an SSAPlace to every value that needs one: every non-root,
        # non-const, non-undef instruction (phis included). Deterministic id.
        place_of = {}
        counter = 0
        for bid in range(nb):
            istart = self.blocks[bid].instr_start
            icount = self.blocks[bid].instr_count
            for i in range(istart, istart + icount):
                op = self.instrs[i].op
                if op == OPX_CONST or op == OPX_UNDEF:
                    continue
                if self.instrs[i].flags & FLAG_STMT_ROOT:
                    continue
                if op == OPX_PHI:
                    nm = self.names[self.temps[self.instrs[i].aux].name_id]
                else:
                    nm = "v"
                place_of[i] = SSAPlace(nm, counter)
                counter += 1

        for bid in range(nb):
            blk = py_blocks[bid]
            blk.phis = self._export_phis(bid, place_of, py_blocks, incoming)
            istart = self.blocks[bid].instr_start
            icount = self.blocks[bid].instr_count
            stmts = []
            for i in range(istart, istart + icount):
                op = self.instrs[i].op
                if op == OPX_CONST or op == OPX_UNDEF or op == OPX_PHI:
                    continue
                if self.instrs[i].flags & FLAG_STMT_ROOT:
                    if op == OPX_SET:
                        place_obj = self._ssa_export_place(self.instrs[i].aux, place_of)
                        value = self._ssa_ref(<int32_t>self.args[self.instrs[i].arg_start], place_of)
                        stmts.append(IRSet(place_obj, value))
                    else:
                        stmts.append(self._ssa_build_op(i, place_of))
                else:
                    stmts.append(IRSet(place_of[i], self._ssa_build_tree(i, place_of)))
            blk.statements = stmts
            tv = self.blocks[bid].test_val
            if tv >= 0:
                blk.test = self._ssa_ref(tv, place_of)
            else:
                blk.test = IRConst(0)

        self._wire_edges(py_blocks)
        return py_blocks[self.entry_block]

    def _ssa_build_tree(self, int32_t vid, dict place_of):
        # Shallow RHS tree for a materialized value: operands referenced by place.
        cdef uint16_t op = self.instrs[vid].op
        if op == OPX_GET:
            return IRGet(self._ssa_export_place(self.instrs[vid].aux, place_of))
        return self._ssa_build_op(vid, place_of)

    def _ssa_build_op(self, int32_t vid, dict place_of):
        cdef uint16_t op = self.instrs[vid].op
        cdef int32_t astart = self.instrs[vid].arg_start
        cdef int32_t nargs = self.instrs[vid].nargs
        cdef int32_t k
        op_member = _ID_TO_OP[op]
        arg_objs = [self._ssa_ref(<int32_t>self.args[astart + k], place_of) for k in range(nargs)]
        if op_member.pure:
            return IRPureInstr(op_member, arg_objs)
        return IRInstr(op_member, arg_objs)

    def _ssa_ref(self, int32_t vid, dict place_of):
        # A value in read/operand position -> an IR expression.
        cdef uint16_t op = self.instrs[vid].op
        if op == OPX_CONST:
            return self._make_const(self.consts[self.instrs[vid].aux], self.instrs[vid].flags & FLAG_CONST_IS_INT)
        if op == OPX_UNDEF:
            return IRGet(SSAPlace("undef", 0))
        return IRGet(place_of[vid])

    def _ssa_phi_src(self, int32_t vid, dict place_of):
        # A value as a phi operand -> a place (or an inlined constant).
        cdef uint16_t op = self.instrs[vid].op
        if op == OPX_CONST:
            return self._make_const(self.consts[self.instrs[vid].aux], self.instrs[vid].flags & FLAG_CONST_IS_INT)
        if op == OPX_UNDEF:
            return SSAPlace("undef", 0)
        return place_of[vid]

    def _ssa_export_place(self, int32_t pid, dict place_of):
        cdef uint8_t kind = self.places[pid].kind
        cdef uint8_t flags = self.places[pid].flags
        cdef int32_t block_ref = self.places[pid].block_ref
        cdef int32_t index_val = self.places[pid].index_val
        cdef int32_t offset = self.places[pid].offset
        if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
            block_obj = TempBlock(self.names[self.temps[block_ref].name_id], self.temps[block_ref].size)
        elif kind == PLACE_REAL_BLOCK:
            if flags & PLACE_BLOCK_IS_ENUM:
                block_obj = self._block_enum_by_id[block_ref]
            else:
                block_obj = block_ref
        elif kind == PLACE_DYNAMIC_BLOCK:
            block_obj = self._ssa_ref(block_ref, place_of)
        else:
            raise AssertionError("Bad place kind")
        if index_val < 0:
            return BlockPlace(block_obj, offset, 0)
        return BlockPlace(block_obj, self._ssa_ref(index_val, place_of), offset)

    def _export_phis(self, int32_t bid, dict place_of, list py_blocks, list incoming):
        # Phi operands are stored per incoming edge (the contract order); normalize
        # to the Python per-predecessor format, checking the equal-operand invariant
        # for parallel edges from the same predecessor.
        inc = incoming[bid]
        result = {}
        cdef int32_t pi, k, astart, nargs
        cdef int32_t pstart = self.blocks[bid].phi_start
        cdef int32_t pcount = self.blocks[bid].phi_count
        cdef int32_t src_idx, vid
        for pi in range(pstart, pstart + pcount):
            astart = self.instrs[pi].arg_start
            nargs = self.instrs[pi].nargs
            if nargs != len(inc):
                raise AssertionError("Phi arity does not match incoming edge count")
            per_pred = {}
            # Compare arena value ids (not exported objects) so parallel same-pred
            # operands that carry the SAME interned const compare equal -- exported
            # IRConst(NaN) != IRConst(NaN), and IRConst(-0.0) == IRConst(0.0), both
            # of which the id comparison gets right (distinct NaN/-0.0 intern ids).
            vid_per_src = {}
            for k in range(nargs):
                src_idx = inc[k]
                vid = <int32_t>self.args[astart + k]
                if src_idx in vid_per_src:
                    if vid_per_src[src_idx] != vid:
                        raise ValueError("Parallel edges from the same predecessor carry unequal phi operands")
                    continue
                vid_per_src[src_idx] = vid
                per_pred[py_blocks[src_idx]] = self._ssa_phi_src(vid, place_of)
            result[place_of[pi]] = per_pred
        return result

    # -- python-callable API ----------------------------------------------

    def verify(self):
        """Check arena invariants, raising AssertionError or ValueError on violation.

        Used by debug_run and tests. Python's -O skips these assertions.
        Both forms check structure, with separate rules for SSA dominance
        and non-SSA use within a block.
        """
        cdef int32_t i, b, k, a, astart, nargs, istart, icount, estart, ecount, pid, tv, iv, pi
        cdef int32_t next_edge = 0
        cdef bint ssa = self.is_ssa
        cdef uint16_t op
        cdef uint8_t kind
        cdef double cval
        if not __debug__:
            return True
        if self.n_blocks:
            assert 0 <= self.entry_block < self.n_blocks, "entry block out of range"
        if ssa:
            # Check edge endpoints before building dominators. Keep the
            # import local since analysis cimports this module.
            from sonolus.backend._opt.analysis import _dominators_for_verify

            incoming = _incoming_sources(self)
            dominates = _dominators_for_verify(self)
        for i in range(self.n_instrs):
            b = self.instrs[i].block
            assert 0 <= b < self.n_blocks, f"instr {i}: block {b} out of range"
            astart = self.instrs[i].arg_start
            nargs = self.instrs[i].nargs
            assert nargs >= 0, f"instr {i}: negative nargs"
            assert 0 <= astart <= self.n_args - nargs, f"instr {i}: args slice out of range"
            op = self.instrs[i].op
            if op == OPX_PHI:
                assert ssa, f"instr {i}: OPX_PHI outside SSA form"
                # Phi operands may reference later instrs (back edges); each
                # operand's def dominates the corresponding predecessor's exit.
                _verify_phi(self, i, incoming[b], dominates)
            else:
                for k in range(nargs):
                    a = <int32_t>self.args[astart + k]
                    assert 0 <= a < self.n_instrs, f"instr {i}: arg {a} out of range"
                    assert a < i, f"instr {i}: uses later value {a} (def-before-use)"
                    if ssa:
                        assert dominates(self.instrs[a].block, b), (
                            f"instr {i}: arg {a} def does not dominate use"
                        )
                    else:
                        assert self.instrs[a].block == b, f"instr {i}: arg {a} from another block"
            pid = -1
            if op == OPX_CONST:
                assert 0 <= self.instrs[i].aux < self.n_consts, f"instr {i}: const id out of range"
            elif op == OPX_GET or op == OPX_SET:
                pid = self.instrs[i].aux
                assert 0 <= pid < self.n_places, f"instr {i}: place id out of range"
            elif op == OPX_PHI:
                assert 0 <= self.instrs[i].aux < self.n_temps, f"instr {i}: phi temp out of range"
            elif op == OPX_UNDEF:
                assert ssa, f"instr {i}: OPX_UNDEF outside SSA form"
            else:
                assert op < OP_RUNTIME_COUNT, f"instr {i}: unexpected synthetic op {op}"
                if self.instrs[i].aux >= 0:
                    pid = self.instrs[i].aux
                    assert pid < self.n_places, f"instr {i}: fused place id out of range"
                # The FLAG_PURE bit must agree with the static op-metadata table.
                assert bool(self.instrs[i].flags & FLAG_PURE) == _op_pure_c(op), f"instr {i}: purity flag mismatch"
            if pid >= 0:
                for a in (self.places[pid].index_val,
                          self.places[pid].block_ref if self.places[pid].kind == PLACE_DYNAMIC_BLOCK else -1):
                    if a < 0:
                        continue
                    assert a < self.n_instrs, f"instr {i}: address value {a} out of range"
                    assert a < i, f"instr {i}: uses later address value {a} (def-before-use)"
                    if ssa:
                        assert dominates(self.instrs[a].block, b), (
                            f"instr {i}: address value {a} def does not dominate use"
                        )
                    else:
                        assert self.instrs[a].block == b, f"instr {i}: address value {a} from another block"
        for b in range(self.n_blocks):
            istart = self.blocks[b].instr_start
            icount = self.blocks[b].instr_count
            assert icount >= 0 and 0 <= istart <= self.n_instrs - icount, f"block {b}: instr slice out of range"
            for i in range(istart, istart + icount):
                assert self.instrs[i].block == b, f"block {b}: instr {i} claims another block"
            tv = self.blocks[b].test_val
            assert tv == -1 or (0 <= tv < self.n_instrs), f"block {b}: bad test value"
            if tv >= 0:
                if ssa:
                    assert dominates(self.instrs[tv].block, b), f"block {b}: test does not dominate use"
                else:
                    assert self.instrs[tv].block == b, f"block {b}: test from another block"
            estart = self.blocks[b].edge_start
            ecount = self.blocks[b].edge_count
            assert ecount >= 0 and 0 <= estart <= self.n_edges - ecount, f"block {b}: edge slice out of range"
            # SSA sealing relies on incoming edges being ordered by predecessor.
            if ecount:
                assert estart == next_edge, f"block {b}: edges out of source order"
                next_edge += ecount
            # Edge-shape contract (ir.pxd): the terminator is emitted from a
            # {cond: dst} dict (emit.pyx) keyed the SAME way here -- int(cond) for a
            # cond_is_int case, else the float cond, with None for the default edge.
            # Parallel edges that collide on that key are unambiguous only when they
            # share one dst (the dict keeps a single entry); colliding edges to
            # DIFFERENT dsts would silently emit a last-wins terminator, so reject
            # only those. -0.0/+0.0 fold together (int()/float ==) and NaN conds
            # never collide (distinct float keys), matching emit exactly.
            seen_conds = {}
            for i in range(estart, estart + ecount):
                assert self.edges[i].src == b, f"block {b}: edge {i} has wrong src"
                assert 0 <= self.edges[i].dst < self.n_blocks, f"block {b}: edge {i} bad dst"
                assert self.edges[i].cond_kind == EDGE_COND_NONE or self.edges[i].cond_kind == EDGE_COND_VALUE
                if self.edges[i].cond_kind == EDGE_COND_NONE:
                    cond_key = None
                else:
                    cval = self.edges[i].cond
                    cond_key = int(cval) if self.edges[i].cond_is_int else cval
                if cond_key in seen_conds:
                    assert seen_conds[cond_key] == self.edges[i].dst, (
                        f"block {b}: parallel edges with the same case {cond_key} target different blocks"
                    )
                else:
                    seen_conds[cond_key] = self.edges[i].dst
            # Phi bookkeeping: phi_count leading OPX_PHI instrs at phi_start; each
            # phi has exactly one operand per incoming edge.
            pi = self.blocks[b].phi_start
            assert self.blocks[b].phi_count >= 0
            if self.blocks[b].phi_count > 0:
                assert ssa, f"block {b}: phis outside SSA form"
                assert istart <= pi <= istart + icount - self.blocks[b].phi_count, f"block {b}: invalid phi slice"
                for i in range(pi, pi + self.blocks[b].phi_count):
                    assert self.instrs[i].op == OPX_PHI, f"block {b}: phi slice not all OPX_PHI"
        assert next_edge == self.n_edges, "edges outside block slices"
        for pid in range(self.n_places):
            kind = self.places[pid].kind
            if kind == PLACE_TEMP_SCALAR or kind == PLACE_TEMP_ARRAY or kind == PLACE_TEMP_SIZE0:
                assert 0 <= self.places[pid].block_ref < self.n_temps, f"place {pid}: temp id out of range"
            elif kind == PLACE_DYNAMIC_BLOCK:
                assert 0 <= self.places[pid].block_ref < self.n_instrs, f"place {pid}: block value out of range"
            iv = self.places[pid].index_val
            assert iv == -1 or (0 <= iv < self.n_instrs), f"place {pid}: bad index value"
        return True

    def stats(self):
        """Return element counts and the reserved size of the arena buffers."""
        cdef int32_t i
        cdef int32_t nphi = 0
        cdef int32_t roots = 0
        for i in range(self.n_instrs):
            if self.instrs[i].op == OPX_PHI:
                nphi += 1
            if self.instrs[i].flags & FLAG_STMT_ROOT:
                roots += 1
        cdef uint64_t buffer_bytes = (
            <uint64_t>self.cap_instrs * sizeof(Instr) + self.cap_args * sizeof(uint32_t)
            + self.cap_blocks * sizeof(BlockInfo) + self.cap_edges * sizeof(Edge)
            + self.cap_consts * sizeof(double) + self.cap_places * sizeof(PlaceInfo)
            + self.cap_temps * sizeof(TempInfo)
        )
        return {
            "instrs": self.n_instrs,
            "blocks": self.n_blocks,
            "edges": self.n_edges,
            "consts": self.n_consts,
            "places": self.n_places,
            "temps": self.n_temps,
            "args": self.n_args,
            "phis": nphi,
            "statement_roots": roots,
            "buffer_bytes": buffer_bytes,
        }

    def intern_const(self, value):
        """Intern a numeric constant, returning its const id (test/kernel API)."""
        return self._intern_const(<double>float(value))

    def get_const(self, int cid):
        """Read back an interned constant as a Python float (bit-exact)."""
        if cid < 0 or cid >= self.n_consts:
            raise IndexError("Const id out of range")
        return self.consts[cid]


# --------------------------------------------------------------------------
# Op-table introspection (proves the generated static C table is readable and
# lets test_ops_sync cross-check the *compiled* table against ops.py).
# --------------------------------------------------------------------------

def op_table_size():
    return OP_TABLE_SIZE


def op_runtime_count():
    return OP_RUNTIME_COUNT


def op_table_entry(int op_id):
    if op_id < 0 or op_id >= OP_TABLE_SIZE:
        raise IndexError("Op id out of range")
    cdef const char* nm = SONOLUS_OP_NAMES[op_id]
    return (
        (<bytes>nm).decode("ascii"),
        <int>SONOLUS_OP_PURE[op_id],
        <int>SONOLUS_OP_SIDE_EFFECTS[op_id],
        <int>SONOLUS_OP_CONTROL_FLOW[op_id],
    )


# --------------------------------------------------------------------------
# Marshal / debug entry points (Python-visible).
# --------------------------------------------------------------------------

def marshal_in(entry, mode=None, callback=None):
    """Marshal a Python BasicBlock CFG into a fresh arena ``Func`` (GIL held)."""
    cdef Func func = Func()
    func._marshal(entry, mode, callback)
    return func


def marshal_context(entry, mode=None, callback=None):
    """Marshal a Context graph into a new arena without modifying the graph."""
    cdef Func func = Func()
    func._marshal_context(entry, mode, callback)
    return func


def release_context(entry, stats=None):
    """Optionally count the reachable graph before deleting its outgoing links."""
    contexts = _reachable_contexts(entry)
    cdef Py_ssize_t edges = 0, statements = 0
    if stats is not None:
        for context in contexts:
            edges += len(context.outgoing)
            statements += len(context.statements)
        stats["blocks"] = len(contexts)
        stats["edges"] = edges
        stats["statements"] = statements
    for context in contexts:
        del context.outgoing


def to_basic_blocks(func):
    """Export an arena ``Func`` back to a fresh Python BasicBlock CFG."""
    if not isinstance(func, Func):
        raise TypeError("Expected a Func arena")
    return (<Func>func)._export()


# Debug phase registry: name -> callable(Func) -> Func. Populated by the driver
# module on import (see driver.pyx); debug_run consults it below.
_PHASE_REGISTRY = {}


def register_phase(name, fn):
    """Register a named debug phase (``Func -> Func``) for `debug_run`."""
    _PHASE_REGISTRY[name] = fn


def debug_run(entry, mode=None, callback=None, phases=None):
    """Marshal in, run the named registry phases in order, export back (debug/test API)."""
    cdef Func func = Func()
    func._marshal(entry, mode, callback)
    func.verify()
    if phases:
        # The driver registers the phases on import; import it lazily (it cimports
        # ir, so importing at ir load time would be a cycle) to populate the table.
        if not _PHASE_REGISTRY:
            from sonolus.backend._opt import driver as _driver  # noqa: F401
        for ph in phases:
            fn = _PHASE_REGISTRY.get(ph)
            if fn is None:
                raise ValueError(f"Unknown optimizer phase {ph!r}")
            func = fn(func)
            func.verify()
    return func._export()


def marshal_stats(entry, mode=None, callback=None):
    """Marshal in and return arena element counts (does not export)."""
    cdef Func func = Func()
    func._marshal(entry, mode, callback)
    return func.stats()
