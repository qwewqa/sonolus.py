# cython: language_level=3
"""Optimizer driver: level dispatch and the per-callback pipeline.

Keeps the toolchain-proof helpers (``compiled`` / ``nogil_sum``) that
``tests/backend/test_opt_toolchain.py`` exercises, and wires the optimization
pipelines. The authoritative per-level pipeline description lives on ``_pipeline``.

The thin Python shim ``sonolus/backend/optimize/__init__.py`` (``run_passes`` /
``optimize_and_finalize`` / ``cfg_to_engine_node``) calls the ``*_cfg`` entry
points below with a level *name*; ``compile_mode`` traces callbacks into Context
graphs and marshals those directly into the native arena.
``allocate=False`` (visualize_cfg) stops after ``lower_from_ssa`` (or after
``cfg_cleanup`` at minimal), leaving temp places unallocated.

This module also populates the phase registry consulted by ``ir.debug_run``,
registering the pipeline phases (``cfg_cleanup``, ``ssa``, ``unssa``, ``ifconv``,
``lower``, ``dominators``) and the allocators (``bump``, ``packing``, ``try_bump``,
``minimal``). For example, ``debug_run(cfg, phases=["cfg_cleanup", "minimal"])`` runs the -O0 pipeline.
"""

from libc.stdint cimport int32_t

from sonolus.backend._opt.ir cimport Func
from sonolus.backend._opt.midend cimport build_ssa, cfg_cleanup, midend_round, midend_standard, out_of_ssa
from sonolus.backend._opt.analysis cimport compute_dominators
from sonolus.backend._opt.lower cimport (
    ALLOC_BUMP,
    ALLOC_MINIMAL,
    ALLOC_PACKING,
    ALLOC_TRY_BUMP,
    allocate_func,
    fuse_copy,
    fuse_rmw,
    fuse_store_results,
    if_convert,
    lower_from_ssa,
)
from sonolus.backend._opt.emit cimport emit_func

import os
from contextlib import nullcontext

from sonolus.backend._opt.ir import marshal_context, marshal_in, register_phase, release_context, to_basic_blocks
from sonolus.backend.optimize.flow import cfg_to_text
from sonolus.backend.optimize import profiling as _prof

# Debug tracing: when ``SONOLUS_OPT_TRACE=1`` is set in the environment, the
# pipeline exports and prints the CFG after each pass so a contributor can watch
# the IR evolve. Read once at import (like a build flag); the common (untraced)
# path pays only a cheap module-global check per stage.
_TRACE = os.environ.get("SONOLUS_OPT_TRACE") == "1"


def _trace_dump(func, str label):
    """Print ``cfg_to_text`` of ``func`` under a labelled header (GIL held)."""
    print(f"===== SONOLUS_OPT_TRACE: after {label} =====")
    print(cfg_to_text(to_basic_blocks(func)))


# --------------------------------------------------------------------------
# Toolchain-proof helpers (used by test_opt_toolchain.py).
# --------------------------------------------------------------------------

def compiled() -> bool:
    """Return True from compiled code, proving the extension loaded."""
    return True


cdef long _triangular(long n) noexcept nogil:
    """Sum ``0 .. n-1`` in a GIL-free region."""
    cdef long total = 0
    cdef long i
    for i in range(n):
        total += i
    return total


def nogil_sum(long n) -> int:
    """Compute ``sum(range(n))`` inside a ``with nogil:`` block."""
    cdef long result
    with nogil:
        result = _triangular(n)
    return result


# --------------------------------------------------------------------------
# Level dispatch.
# --------------------------------------------------------------------------

cdef enum:
    LEVEL_MINIMAL = 0
    LEVEL_FAST = 1
    LEVEL_STANDARD = 2


cdef int _level_code(object level) except -1:
    if level == "minimal":
        return LEVEL_MINIMAL
    if level == "fast":
        return LEVEL_FAST
    if level == "standard":
        return LEVEL_STANDARD
    raise ValueError(
        f"Unknown optimization level {level!r} (expected 'minimal', 'fast', or 'standard')"
    )


cdef Func _pipeline(object entry, int level, object mode, object callback, bint allocate, bint from_context):
    """Marshal the graph and run the selected pipeline, returning a fresh arena.

    Single authoritative description of what each level runs:

        minimal  (-O0): cfg_cleanup -> bump allocation or store-preserving packing.
        fast     (-O1): cfg_cleanup -> build_ssa
                        -> midend_round(allow_repeat=False) -> lower_from_ssa
                        -> try-bump allocation -> fuse_rmw -> fuse_copy -> fuse_store_results. No LICM /
                        rewrite_switch / if-conversion (iteration speed over
                        codegen quality).
        standard (-O2): cfg_cleanup -> build_ssa -> midend_standard -> if_convert
                        -> lower_from_ssa -> packing allocation -> fuse_rmw -> fuse_copy -> fuse_store_results.

    ``midend_round`` runs SCCP -> simplify/GVN -> DCE over the SSA arena
    (repeating once when ``allow_repeat`` and something changed).
    ``midend_standard`` runs that core plus LICM and rewrite_switch, repeating
    the core once on change. ``if_convert`` (standard only) folds
    diamonds/triangles/{VALUE C, NONE} blocks into ``If`` expression selects over
    SSA while phis still exist, relying on must-fold flags that ``lower_from_ssa``
    honors. ``lower_from_ssa`` is the real out-of-SSA + treeify + coalesce +
    phi-free cleanup + normalize_switch that supersedes the naive ``out_of_ssa``,
    producing a legal non-SSA arena ready for ``allocate_func`` + emission.
    ``fuse_rmw`` (fast/standard, post-allocation) fuses place-based
    read-modify-write over the allocated arena. ``fuse_copy`` then combines
    contiguous copies and zero stores using the allocated addresses.
    ``fuse_store_results`` embeds stores in subsequent reads that can use their
    returned values without changing evaluation order.

    Midend passes can return their input or build a new arena. Allocation and
    fusion rewrite the final arena in place.

    ``allocate=False`` returns the pre-allocation form: post-cfg_cleanup for
    minimal, post-lower_from_ssa (temps unallocated) for fast/standard.
    """
    cdef bint prof = _prof.enabled
    cdef int32_t slots = 0
    cdef int32_t* temp_slots = &slots if prof else NULL
    cdef long long t0 = 0
    # Reuse one local so a replaced arena can be reclaimed immediately.
    cdef Func func
    if prof: t0 = _prof.now_ns()
    if from_context:
        func = <Func>marshal_context(entry, mode, callback)
    else:
        func = <Func>marshal_in(entry, mode, callback)
    if prof: _prof.record("marshal_in", _prof.now_ns() - t0, func)

    if prof: t0 = _prof.now_ns()
    func = cfg_cleanup(func, False)
    if prof: _prof.record("cfg_cleanup", _prof.now_ns() - t0, func)
    if _TRACE:
        _trace_dump(func, "cfg_cleanup")
    if level == LEVEL_MINIMAL:
        if allocate:
            if prof: t0 = _prof.now_ns()
            allocate_func(func, ALLOC_MINIMAL, temp_slots)
            if prof: _prof.record("allocate", _prof.now_ns() - t0, func, temp_slots=slots)
            if _TRACE:
                _trace_dump(func, "allocate(minimal)")
        return func

    if prof: t0 = _prof.now_ns()
    func = build_ssa(func)
    if prof: _prof.record("build_ssa", _prof.now_ns() - t0, func)
    if _TRACE:
        _trace_dump(func, "build_ssa")

    if prof: t0 = _prof.now_ns()
    if level == LEVEL_FAST:
        func = midend_round(func, False)
    else:
        func = midend_standard(func)
    if prof: _prof.record("midend", _prof.now_ns() - t0, func)
    if _TRACE:
        _trace_dump(func, "midend_round" if level == LEVEL_FAST else "midend_standard")

    if level == LEVEL_STANDARD:
        if prof: t0 = _prof.now_ns()
        func = if_convert(func)
        if prof: _prof.record("if_convert", _prof.now_ns() - t0, func)
        if _TRACE:
            _trace_dump(func, "if_convert")

    if prof: t0 = _prof.now_ns()
    func = lower_from_ssa(func)
    if prof: _prof.record("lower", _prof.now_ns() - t0, func)
    if _TRACE:
        _trace_dump(func, "lower_from_ssa")
    if allocate:
        if prof: t0 = _prof.now_ns()
        allocate_func(func, ALLOC_TRY_BUMP if level == LEVEL_FAST else ALLOC_PACKING, temp_slots)
        fuse_rmw(func)
        fuse_copy(func)
        fuse_store_results(func)
        if prof: _prof.record("allocate", _prof.now_ns() - t0, func, temp_slots=slots)
        if _TRACE:
            strategy = "try_bump" if level == LEVEL_FAST else "packing"
            _trace_dump(func, f"allocate({strategy})+fuse_rmw+fuse_copy+fuse_store_results")
    return func


# --------------------------------------------------------------------------
# Python-callable entry points (used by the optimize/__init__ shim).
# --------------------------------------------------------------------------

def run_pipeline_cfg(entry, level, mode=None, callback=None, allocate=True):
    """marshal_in -> level pipeline -> (allocate) -> to_basic_blocks.

    ``allocate=False`` stops before allocation (for ``visualize_cfg``), leaving
    temp places unallocated (post-lower_from_ssa for fast/standard, post-cleanup
    for minimal).
    """
    cdef int lvl = _level_code(level)
    cdef bint prof = _prof.enabled
    cdef long long t0 = 0
    cdef Func result = _pipeline(entry, lvl, mode, callback, allocate, False)
    if prof: t0 = _prof.now_ns()
    bb = to_basic_blocks(result)
    if prof: _prof.record("marshal_out", _prof.now_ns() - t0)
    return bb


def optimize_and_finalize_cfg(entry, level, mode=None, callback=None):
    """Optimize a BasicBlock CFG and emit an EngineNode without modifying the CFG."""
    cdef int lvl = _level_code(level)
    cdef bint prof = _prof.enabled
    cdef long long t0 = 0
    cdef Func result = _pipeline(entry, lvl, mode, callback, True, False)
    if prof: t0 = _prof.now_ns()
    node = emit_func(result)
    if prof: _prof.record("emit", _prof.now_ns() - t0)
    return node


def optimize_and_finalize_context(entry, level, mode=None, callback=None):
    """Optimize a Context graph and emit an EngineNode without modifying the graph."""
    cdef int lvl = _level_code(level)
    cdef bint prof = _prof.enabled
    cdef long long t0 = 0
    cdef Func result = _pipeline(entry, lvl, mode, callback, True, True)
    if prof: t0 = _prof.now_ns()
    node = emit_func(result)
    if prof: _prof.record("emit", _prof.now_ns() - t0)
    return node


# --------------------------------------------------------------------------
# Per-mode callback compilation. The frontend factory is passed in because
# importing build.compile here would create an import cycle.
# Archetype callback results contain {"index", "order"}; global callbacks store
# only the node index.
# --------------------------------------------------------------------------

# Resolve dependencies on first compilation to avoid import cycles.
_MODE_STATE = None
_OUTPUT_GEN = None
_LEVEL_NAME = None
_STANDARD_LEVEL = None
_PLAY_MODE = None
_COMPILATION_ERROR = None


cdef _ensure_compile_deps():
    global _MODE_STATE, _OUTPUT_GEN, _LEVEL_NAME, _STANDARD_LEVEL, _PLAY_MODE
    global _COMPILATION_ERROR
    if _MODE_STATE is None:
        from sonolus.backend.optimize import (
            STANDARD_PASSES as _sp,
            _level_name as _ln,
        )
        from sonolus.backend.mode import Mode as _mode
        from sonolus.build.node import OutputNodeGenerator as _og
        from sonolus.script.internal.context import ModeContextState as _ms
        from sonolus.script.internal.error import CompilationError as _ce
        _MODE_STATE = _ms
        _OUTPUT_GEN = _og
        _LEVEL_NAME = _ln
        _STANDARD_LEVEL = _sp
        _PLAY_MODE = _mode.PLAY
        _COMPILATION_ERROR = _ce


cdef object _optimize_traced(traced, level, mode, cb_name, arch_name):
    # Optimizer failures lack source locations. Identify the affected callback
    # without changing the diagnostic for errors raised while tracing it.
    try:
        return optimize_and_finalize_context(traced, _LEVEL_NAME(level), mode, cb_name)
    except _COMPILATION_ERROR:
        raise
    except Exception as e:
        location = f"callback {cb_name!r}"
        if arch_name is not None:
            location = f"{location} of archetype {arch_name!r}"
        raise _COMPILATION_ERROR(
            f"Optimization failed for {location} in {getattr(mode, 'name', mode)} mode: {e}"
        ) from e


def compile_mode(
    mode,
    project_state,
    archetypes,
    global_callbacks,
    callback_to_context,
    level=None,
    validate_only=False,
    entity_block_lengths=(64, 32, 32),
):
    """Compile callbacks and release their Context graphs after success.

    Validation traces callbacks without running the optimizer or emitting nodes.
    """
    _ensure_compile_deps()
    if level is None:
        level = _STANDARD_LEVEL

    mode_state = _MODE_STATE(mode, archetypes, entity_block_lengths)
    nodes = _OUTPUT_GEN()
    results = {}

    def compile_callback(cb, cb_name, archetype=None):
        arch_name = archetype.name if archetype is not None else None
        with (_prof.callback(mode.name, arch_name, cb_name) if _prof.enabled else nullcontext()) as trace:
            traced = callback_to_context(project_state, mode_state, cb, cb_name, archetype)
            if not validate_only:
                node = _optimize_traced(traced, level, mode, cb_name, arch_name)
            # Keep the graph intact on failure for exception tracebacks and debugging.
            release_context(traced, trace)
            return 0 if validate_only else nodes.add(node)

    # Tracing order determines project_state ROM, constant and debug-string indices
    # and mode_state global-memory offsets. Node registration order determines output
    # node indices. Keep callback processing serial and ordered for reproducible output.
    base_archetype_entries = {}

    if archetypes is not None:
        base_archetypes = []
        seen_base_archetypes = set()
        for a in archetypes:
            base = getattr(a, "_derived_base_", a)
            if base not in seen_base_archetypes:
                seen_base_archetypes.add(base)
                base_archetypes.append(base)

        for archetype in base_archetypes:
            archetype._init_fields()

            imports = []
            for name, import_info in archetype._imported_keys_.items():
                import_entry = {"name": name, "index": import_info.index}
                if import_info.default is not None:
                    import_entry["def"] = import_info.default
                imports.append(import_entry)

            archetype_data = {
                "name": archetype.name,
                "hasInput": archetype.is_scored,
                "imports": imports,
            }
            if mode == _PLAY_MODE:
                archetype_data["exports"] = [*archetype._exported_keys_]

            callback_items = [
                (cb_name, cb_info, archetype._callbacks_[cb_name])
                for cb_name, cb_info in archetype._supported_callbacks_.items()
                if cb_name in archetype._callbacks_
                and archetype._callbacks_[cb_name] not in archetype._default_callbacks_
            ]

            for cb_name, cb_info, cb in callback_items:
                cb_order = getattr(cb, "_callback_order_", 0)
                if not cb_info.supports_order and cb_order != 0:
                    raise ValueError(f"Callback '{cb_name}' does not support a non-zero order")
                archetype_data[cb_info.name] = {
                    "index": compile_callback(cb, cb_info.name, archetype),
                    "order": cb_order,
                }

            base_archetype_entries[archetype] = archetype_data

    if global_callbacks is not None:
        for cb_info, cb in global_callbacks:
            results[cb_info.name] = compile_callback(cb, cb_info.name)

    if archetypes is not None:
        results["archetypes"] = [
            {**base_archetype_entries[getattr(a, "_derived_base_", a)], "name": a.name, "hasInput": a.is_scored}
            for a in archetypes
        ]

    results["nodes"] = nodes.get()
    return results


# --------------------------------------------------------------------------
# Debug phase registry (consulted by ir.debug_run).
# --------------------------------------------------------------------------

def _phase_cfg_cleanup(func):
    return cfg_cleanup(<Func>func, False)


def _phase_ssa(func):
    return build_ssa(<Func>func)


def _phase_unssa(func):
    return out_of_ssa(<Func>func)


def _phase_ifconv(func):
    return if_convert(<Func>func)


def _phase_lower(func):
    return lower_from_ssa(<Func>func)


def _phase_dominators(func):
    compute_dominators(<Func>func)
    return func


def _phase_bump(func):
    allocate_func(<Func>func, ALLOC_BUMP)
    return func


def _phase_packing(func):
    allocate_func(<Func>func, ALLOC_PACKING)
    return func


def _phase_try_bump(func):
    allocate_func(<Func>func, ALLOC_TRY_BUMP)
    return func


def _phase_minimal(func):
    allocate_func(<Func>func, ALLOC_MINIMAL)
    return func


def _phase_copy(func):
    fuse_copy(<Func>func)
    return func


def _phase_store_results(func):
    fuse_store_results(<Func>func)
    return func


register_phase("store_results", _phase_store_results)
register_phase("copy", _phase_copy)
register_phase("cfg_cleanup", _phase_cfg_cleanup)
register_phase("ssa", _phase_ssa)
register_phase("unssa", _phase_unssa)
register_phase("ifconv", _phase_ifconv)
register_phase("lower", _phase_lower)
register_phase("dominators", _phase_dominators)
register_phase("bump", _phase_bump)
register_phase("packing", _phase_packing)
register_phase("try_bump", _phase_try_bump)
register_phase("minimal", _phase_minimal)
