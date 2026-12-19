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


cdef inline bint bs_get(const uint64_t* bs, int32_t i) noexcept nogil:
    return <bint>((bs[i >> 6] >> (i & 63)) & <uint64_t>1)


cdef inline void bs_set(uint64_t* bs, int32_t i) noexcept nogil:
    bs[i >> 6] |= (<uint64_t>1 << (i & 63))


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

    # Per-block bitsets over temp ids. Only the debug API requests dense live_in.
    cdef uint64_t* live_in    # NULL when materialize_live_in is False
    cdef BitRows live_out

    # Forward may-def sets. Store only words with at least one array write.
    cdef vector[uint64_t] array_written   # mask over all temps
    cdef vector[int32_t] array_words      # compact word -> original word
    cdef uint64_t* array_defs_out         # n_blocks * array_words.size()

    # Per-instruction facts needed after convergence. Reconstruct full live
    # sets one block at a time from live_out on the unchanged arena.
    cdef vector[uint8_t] is_array_init    # first write to this array
    cdef vector[uint8_t] target_live      # temp target live immediately after this store

    cdef void live_at_end(self, int32_t b, LiveSet live) noexcept nogil
    cdef bint step_backward(self, int32_t i, LiveSet live) noexcept nogil
    cdef object _bitset_names(self, const uint64_t* bs)


cdef Liveness compute_liveness(Func func, bint materialize_live_in=*)


# --------------------------------------------------------------------------
# Dominators (Cooper-Harvey-Kennedy iterative idom over RPO).
#
# Block ids are already reverse-postorder (marshal / cfg_cleanup number them so),
# so id order == RPO and the idom intersection compares ids directly. Results:
#
# * ``idom[b]``          immediate dominator (idom[entry] == entry); also written
#                        back into ``func.blocks[b].idom`` (the reserved field).
# * dom-tree children    CSR (``child_head`` / ``child_list``).
# * ``tin`` / ``tout``   Euler-tour in/out numbers over the dom tree, giving an
#                        O(1) ``dominates(a, b)`` query (a dom b iff a's interval
#                        contains b's).
# --------------------------------------------------------------------------

cdef class Dominators:
    cdef Func func
    cdef int32_t n_blocks
    cdef int32_t* idom          # [nb]      immediate dominator (idom[entry]==entry)
    cdef int32_t* tin           # [nb]      Euler-tour enter time over the dom tree
    cdef int32_t* tout          # [nb]      Euler-tour exit time
    cdef int32_t* pred_head     # [nb+1]    predecessor CSR offsets
    cdef int32_t* pred_src      # [ne]      predecessor block ids
    cdef int32_t* child_head    # [nb+1]    dom-tree child CSR offsets
    cdef int32_t* child_list    # [nb]      dom-tree children (each non-entry once)

    # a dominates b (reflexive: a dom a). O(1) via the Euler intervals.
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
# * ``depth[b]``       number of loops containing block ``b`` (0 == not in a loop).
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
    cdef Func func
    cdef int32_t n_blocks
    cdef int32_t n_loops
    cdef int32_t nwb                # 64-bit words per block-bitset
    cdef int32_t* depth             # [nb]        loop-nesting depth of each block
    cdef int32_t* innermost         # [nb]        innermost loop id, or -1
    cdef int32_t* header            # [n_loops]   header block of each loop
    cdef int32_t* parent            # [n_loops]   enclosing loop id, or -1
    cdef int32_t* loop_depth        # [n_loops]   nesting depth of each loop (>=1)
    cdef uint64_t* body             # [n_loops*nwb] membership bitset over block ids

    cdef bint in_loop(self, int32_t loop_id, int32_t block) noexcept nogil
    cdef bint crosses_loop(self, int32_t def_block, int32_t use_block) noexcept nogil


cdef LoopForest compute_loops(Func func, Dominators D)
