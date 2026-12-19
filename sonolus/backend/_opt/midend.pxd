# cython: language_level=3
"""cdef API for the mid-end passes.

Other optimizer modules cimport these to run the mid-end over an arena ``Func``:
``cfg_cleanup`` (structural CFG cleanup), ``build_ssa`` / ``out_of_ssa`` (SSA
construction and naive de-SSA), and the ``midend_round`` / ``midend_standard``
orchestrators plus the individual SSA passes. The Python-visible ``run_*``
wrappers (marshal_in -> passes -> to_basic_blocks) live in ``midend.pyx`` for
tests/debugging.
"""

from libc.stdint cimport int32_t, int64_t
from libcpp.vector cimport vector

from sonolus.backend._opt.ir cimport Func


# Shared by mid-end rebuilds and if-conversion. The mid-end folds known
# constant address indices. If-conversion preserves the source addresses.
cdef int32_t copy_ssa_value(
    Func dst, Func src, int32_t ni, int32_t old, int32_t block, int32_t arg,
    const vector[int32_t]& newidx, dict places, dict overrides, bint bake_indices,
) except -1
cdef void remap_undef(Func dst, Func src, const vector[int32_t]& newidx) except *


# ``func`` MUST be non-SSA (no OPX_PHI): cfg_cleanup is not phi-aware and raises
# ValueError on an SSA-form arena. ``phi_safe`` only disables tail-duplication
# (used by the post-phi-elimination lower_from_ssa layout pass), NOT phi handling.
cdef Func cfg_cleanup(Func func, bint phi_safe, bint flatten=*)
cdef Func build_ssa(Func func)
cdef Func out_of_ssa(Func func)
cdef int32_t _MAX_FOLD_DEPTH

# Fast runs SCCP, GVN and DCE once. Standard adds LICM and switch
# rewriting, then repeats the core passes if anything changed.
cdef Func midend_round(Func func, bint allow_repeat)
cdef Func midend_standard(Func func)

# All of these passes take and return SSA. A pass can return its input.
cdef Func sccp(Func func)
cdef Func gvn(Func func)
cdef Func dce(Func func)
cdef Func licm(Func func)
cdef Func rewrite_switch(Func func)


# Location is needed only for a single use. A phi use takes precedence
# over ordinary uses, since lowering must materialize its nonconstant operands.
cdef struct ValueUses:
    int64_t count
    int32_t block  # -1 if any use is in a phi
    int32_t position


cdef void collect_uses(Func src, vector[ValueUses]& uses, bint include_roots=*) except *


cdef bint _bake_const_index(Func src, int32_t* off, int32_t* iv) noexcept


cdef class _UnSSA:
    cdef Func src
    cdef Func dst
    cdef vector[int32_t] value_temp
    cdef vector[int32_t] edge_pos
    cdef bint bake_indices
    cdef dict array_temp_map
    cdef dict scalar_place
    cdef int32_t undef_place
    cdef int32_t name_counter

    cdef void _analyze(self) except *
    cdef int32_t _new_temp(self, int32_t size) except -1
    cdef int32_t _scalar_place_of(self, int32_t temp) except -1
    cdef int32_t _get_undef_place(self) except -1
    cdef int32_t _map_array_temp(self, int32_t old) except -1
    cdef int32_t _new_place(self, int32_t src_pid, int32_t block) except -1
    cdef int32_t _emit_ref(self, int32_t v, int32_t block) except -1
    cdef int32_t _emit_tree(self, int32_t v, int32_t block) except -1
    cdef int32_t _emit_op(self, int32_t op, int32_t flags, list args, int32_t block) except -1
    cdef void _emit_copies(self, int32_t edge, int32_t block) except *
    cdef Func build(self)
    cdef void _emit_tree_root(self, int32_t v, int32_t block) except *
