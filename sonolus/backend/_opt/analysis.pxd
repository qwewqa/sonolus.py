# cython: language_level=3
"""Liveness, dominators, and loop forest over the arena IR.

Backward dataflow over per-block bitsets indexed by temp id, at *statement*
granularity, plus the forward array-init pass that decides when an
array-element write kills whole-array liveness. Non-SSA form; feeds the
allocators in ``lower.pyx``.

See the module docstring in ``analysis.pyx`` for the full contract.
"""

from libc.stdint cimport int32_t, uint8_t, uint64_t
from libcpp.vector cimport vector

from sonolus.backend._opt.ir cimport Func


cdef inline int32_t mapped_index(const vector[int32_t]& mapping, int32_t old) except -1:
    # A dense id map must still reject a missing or dropped value in release builds.
    if old < 0 or <size_t>old >= mapping.size() or mapping[old] < 0:
        raise KeyError(old)
    return mapping[old]


cdef inline void index_incoming_edges(Func f, vector[int32_t]& counts, vector[int32_t]& positions) except *:
    # Phi operands follow increasing incoming edge id, including parallel edges.
    cdef int32_t e, dst
    counts.clear()
    counts.resize(f.n_blocks, 0)
    positions.resize(f.n_edges)
    for e in range(f.n_edges):
        dst = f.edges[e].dst
        positions[e] = counts[dst]
        counts[dst] += 1


cdef inline int32_t phi_operand(Func f, int32_t phi, int32_t edge, const vector[int32_t]& positions) except -1:
    if edge < 0 or edge >= f.n_edges or f.edges[edge].dst != f.instrs[phi].block:
        raise KeyError(edge)
    cdef int32_t pos = positions[edge]
    if pos >= f.instrs[phi].nargs:
        raise KeyError(edge)
    return <int32_t>f.args[f.instrs[phi].arg_start + pos]


cdef inline bint bs_get(const uint64_t* bs, int32_t i) noexcept nogil:
    return <bint>((bs[i >> 6] >> (i & 63)) & <uint64_t>1)


cdef inline void bs_set(uint64_t* bs, int32_t i) noexcept nogil:
    bs[i >> 6] |= (<uint64_t>1 << (i & 63))


cdef extern from *:
    """
    #if defined(_MSC_VER)
    #include <intrin.h>
    static inline int _sonolus_ctz64(unsigned long long x) {
        unsigned long r;
        _BitScanForward64(&r, x);
        return (int)r;
    }
    #else
    static inline int _sonolus_ctz64(unsigned long long x) {
        return __builtin_ctzll(x);
    }
    #endif
    """
    int _sonolus_ctz64(unsigned long long x) nogil


cdef inline int32_t first_set_bit(int32_t w, uint64_t word) noexcept nogil:
    # Return the bitset index of the lowest set bit in nonzero word w.
    return (w << 6) + _sonolus_ctz64(word)


ctypedef vector[uint64_t] _Tile
ctypedef vector[_Tile] _Page


cdef class BitRows:
    # Allocate 64 x 64 tiles on demand. Group 64 adjacent tiles into
    # a page, so an empty 64 x 4096 region costs one empty vector.
    cdef int32_t stride
    cdef vector[_Page] pages
    cdef vector[vector[int32_t]] active  # allocated word indices per group of 64 rows


cdef inline uint64_t word_at(BitRows rows, int32_t row, int32_t w) noexcept nogil:
    cdef size_t i = <size_t>(row >> 6) * rows.stride + (w >> 6)
    if rows.pages[i].empty() or rows.pages[i][w & 63].empty():
        return 0
    return rows.pages[i][w & 63][row & 63]


cdef inline bint add_word(BitRows rows, int32_t row, int32_t w, uint64_t mask) except -1 nogil:
    # Rows only grow. Allocate a tile and record its column on the first nonzero write.
    if mask == 0:
        return False
    cdef size_t i = <size_t>(row >> 6) * rows.stride + (w >> 6)
    if rows.pages[i].empty():
        rows.pages[i].resize(64)
    if rows.pages[i][w & 63].empty():
        rows.pages[i][w & 63].resize(64)
        rows.active[row >> 6].push_back(w)
    cdef uint64_t* tile = rows.pages[i][w & 63].data()
    cdef uint64_t old = tile[row & 63]
    tile[row & 63] = old | mask
    return tile[row & 63] != old


cdef inline bint has_bit(BitRows rows, int32_t row, int32_t t) noexcept nogil:
    return (word_at(rows, row, t >> 6) & (<uint64_t>1 << (t & 63))) != 0


cdef inline bint add_bit(BitRows rows, int32_t row, int32_t t) except -1 nogil:
    return add_word(rows, row, t >> 6, <uint64_t>1 << (t & 63))


cdef class LiveSet:
    # Mutable scratch bitset with an index of exactly the nonempty words.
    # Space for that index is reserved up front for nogil block replay.
    cdef vector[uint64_t] bits
    cdef vector[int32_t] active  # active[:count] lists the nonempty words, in no particular order
    cdef vector[int32_t] index   # word -> position in active, valid while that word is nonempty
    cdef int32_t count


cdef inline void put_word(LiveSet live, int32_t w, uint64_t word) noexcept nogil:
    cdef int32_t last
    if word and not live.bits[w]:
        live.index[w] = live.count
        live.active[live.count] = w
        live.count += 1
    elif not word and live.bits[w]:
        # Fill the hole with the last word. This also handles removing the last word itself.
        live.count -= 1
        last = live.active[live.count]
        live.active[live.index[w]] = last
        live.index[last] = live.index[w]
    live.bits[w] = word


cdef inline void live_add(LiveSet live, int32_t t) noexcept nogil:
    put_word(live, t >> 6, live.bits[t >> 6] | (<uint64_t>1 << (t & 63)))


cdef inline void live_discard(LiveSet live, int32_t t) noexcept nogil:
    put_word(live, t >> 6, live.bits[t >> 6] & ~(<uint64_t>1 << (t & 63)))


cdef inline void clear_live(LiveSet live) noexcept nogil:
    cdef int32_t i
    for i in range(live.count):
        live.bits[live.active[i]] = 0
    live.count = 0


cdef class Liveness:
    # Owning arena (kept alive; only its C buffers are read in nogil regions).
    cdef Func func

    cdef int32_t n_temps
    cdef int32_t n_words     # 64-bit words per block bitset
    cdef int32_t n_blocks
    cdef int32_t n_instrs

    cdef bint preserve_stores

    # Per-block bitsets over temp ids. Only the debug API requests dense live_in.
    cdef uint64_t* live_in    # NULL when materialize_live_in is False
    cdef BitRows live_out

    # Forward may-def sets use dense indices for written arrays.
    # Consult array_index[t] only when array_written contains t.
    cdef vector[uint64_t] array_written
    cdef vector[int32_t] array_index
    cdef int32_t array_word_count
    cdef uint64_t* array_defs_out

    # Per-instruction facts needed after convergence. Reconstruct full live
    # sets one block at a time from live_out on the unchanged arena.
    cdef vector[uint8_t] is_array_init    # first write to this array
    cdef vector[uint8_t] target_live      # temp target live immediately after this store

    cdef void live_at_end(self, int32_t b, LiveSet live) noexcept nogil
    cdef bint step_backward(self, int32_t i, LiveSet live) noexcept nogil
    cdef object _bitset_names(self, const uint64_t* bs)


cdef void check_exit(Func func) except *
cdef Liveness compute_liveness(Func func, bint materialize_live_in=*, bint preserve_stores=*)


# --------------------------------------------------------------------------
# Dominators (Cooper-Harvey-Kennedy iterative idom over RPO).
#
# Block ids are already reverse-postorder (marshal / cfg_cleanup number them so),
# so id order == RPO and the idom intersection compares ids directly. Results:
#
# * ``idom[b]``          immediate dominator (idom[entry] == entry).
# * dom-tree children    CSR (``child_head`` / ``child_list``).
# * ``tin`` / ``tout``   Half-open preorder interval of each subtree, giving an
#                        O(1) ``dominates(a, b)`` query (a dom b iff a's interval
#                        contains b's).
# --------------------------------------------------------------------------

cdef class Dominators:
    cdef int32_t n_blocks
    cdef int32_t* idom          # [nb]      immediate dominator (idom[entry]==entry)
    cdef int32_t* tin           # [nb]      preorder index over the dom tree
    cdef int32_t* tout          # [nb]      exclusive end of the subtree
    cdef int32_t* pred_head     # [nb+1]    predecessor CSR offsets
    cdef int32_t* pred_src      # [ne]      predecessor block ids
    cdef int32_t* child_head    # [nb+1]    dom-tree child CSR offsets
    cdef int32_t* child_list    # [nb]      dom-tree children (each non-entry once)

    # a dominates b (reflexive: a dom a). O(1) via subtree intervals.
    cdef bint dominates(self, int32_t a, int32_t b) noexcept nogil


cdef Dominators compute_dominators(Func func)


# --------------------------------------------------------------------------
# Loop forest (natural loops from dominator back edges).
#
# A back edge is an edge ``u -> h`` whose head ``h`` dominates its tail ``u``;
# ``h`` is a loop header. The natural loop of a header is the union, over all its
# latches ``u``, of the blocks that reach ``u`` without passing through ``h``
# (standard backward reachability). One loop per distinct header (parallel/multiple
# latches merge). Loops nest by header containment. Used by LICM (hoist targets,
# preheaders):
#
# * ``loop_depth[L]``  nesting depth of loop ``L`` (1 for a top-level loop).
# * ``innermost[b]``   deepest loop id containing ``b`` (or -1).
# * ``header[L]``      the header block of loop ``L``.
# * ``parent[L]``      enclosing loop id (or -1), i.e. the loop tree.
# * ``in_loop(L, b)``  O(1) membership (block bitset).
# * ``crosses_loop(def_b, use_b)`` -- true iff sinking a value defined in
#   ``def_b`` to a use in ``use_b`` would move it into a strictly deeper loop
#   (``use_b`` is in a loop that does not contain ``def_b``); the treeify
#   cross-block fold gate.
# --------------------------------------------------------------------------

cdef class LoopForest:
    cdef int32_t n_blocks
    cdef int32_t n_loops
    cdef vector[int32_t] innermost
    cdef vector[int32_t] header
    cdef vector[int32_t] parent
    cdef vector[int32_t] loop_depth
    cdef BitRows body

    cdef void collect_members(self, int32_t loop_id, vector[int32_t]& result) except *
    cdef bint in_loop(self, int32_t loop_id, int32_t block) noexcept nogil
    cdef bint crosses_loop(self, int32_t def_block, int32_t use_block) noexcept nogil


cdef LoopForest compute_loops(Func func, Dominators D)
