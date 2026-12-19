"""Deep expression-chain regressions (finding C3).

A compile-time-unrolled ``s = s - 1`` accumulation is promoted by mem2reg into an
N-deep single-use chain that treeify folds into ONE expression tree, descended by
every recursive tree walker downstream. Pre-fix this crashed the *process* with a
C-stack overflow (no catchable Python exception), so these tests assert only the
POST-fix behavior: an N=4000 chain lowers, emits, and interprets to a structurally
sane, semantically correct node at both STANDARD and FAST.

Three sibling shapes cover the walkers the straight single-use chain misses:

* multi-use top exercises the duplication decision on a deep tree
* deep runtime-constant if-conversion arm: used to price as cost 1 regardless of
  depth and emit an unbounded FLAG_MUST_FOLD tree past the cap (pre-fix: STANDARD
  crash) -- now ``_IfConv``'s depth-bounded walks reject the conversion;
* ``if_convert`` alone: its ``_is_rtc``/``_arm_cost`` recursion itself used to
  overflow before any conversion decision.

The cap keeps the deepest emitted tree ~_MAX_FOLD_DEPTH deep -- still past
CPython's default recursion limit and the ~1 MB Windows main-thread C stack, so
interpretation runs in a large-stack worker thread with a raised recursion limit.
Right-nested chains keep those emitted walks deep when left-spine flattening
makes an ordinary accumulation shallow.
"""

from __future__ import annotations

import sys
import threading

import pytest

from sonolus.backend._opt import ir, lower  # ruff: ignore[import-private-name]
from sonolus.backend.blocks import PlayBlock
from sonolus.backend.interpret import Interpreter
from sonolus.backend.ir import IRConst, IRGet, IRInstr, IRPureInstr, IRSet
from sonolus.backend.mode import Mode
from sonolus.backend.node import FunctionNode
from sonolus.backend.ops import Op
from sonolus.backend.optimize import (
    FAST_PASSES,
    MINIMAL_PASSES,
    STANDARD_PASSES,
    OptimizerConfig,
    cfg_to_engine_node,
    run_passes,
)
from sonolus.backend.optimize.flow import BasicBlock
from sonolus.backend.place import BlockPlace, TempBlock

# Deep enough to cross the ~2200-frame Windows crash threshold several times over
# (and the _MAX_FOLD_DEPTH=1000 cap ~4 times) while staying quick to build/run.
_N = 4000

# Plain int memory block for the (non-constant) chain seed -- reading it keeps the
# whole chain out of the compile-time constant lattice so it actually survives to
# lowering as a deep tree instead of folding to a single constant.
_SEED_BLOCK = 20

# EngineRom's block id (PLACE_RUNTIME_CONST under PLAY): reads of it seed the
# runtime-constant chains below and are preset in the interpreter for parity runs.
_ROM_BLOCK = 3000

# Mode/callback context under which PlayBlock.RuntimeUpdate is readable but not
# writable (an inlinable, non-runtime-constant seed) and EngineRom is readable.
_PLAY_CFG = OptimizerConfig(Mode.PLAY, "updateSequential")


def _build_chain(n: int, *, right_nested: bool = False) -> BasicBlock:
    """Build a runtime-seeded binary subtraction chain.

    The binary SSA chain reaches scheduling as an n-deep single-use nest, with
    the non-constant seed blocking constant folding. Later left-spine flattening
    preserves every subtraction step; the right-nested variant stays recursive.
    The trailing DebugLog keeps the final value live and observable.
    """
    acc = BlockPlace(TempBlock("acc", 1), 0, 0)
    statements = [IRSet(acc, IRGet(BlockPlace(_SEED_BLOCK, 0, 0)))]
    statements += [
        IRSet(acc, IRPureInstr(Op.Subtract, [IRConst(1), IRGet(acc)] if right_nested else [IRGet(acc), IRConst(1)]))
        for _ in range(n)
    ]
    statements.append(IRInstr(Op.DebugLog, [IRGet(acc)]))
    return BasicBlock(statements=statements)


def _build_multiuse_top_chain(n: int) -> BasicBlock:
    """Build a chain with a read-only seed and two uses of the final value.

    Both uses could recompute the result. The scheduler must account for
    the cost of doing so without recursively descending the whole chain.
    """
    acc = BlockPlace(TempBlock("acc", 1), 0, 0)
    statements = [IRSet(acc, IRGet(BlockPlace(PlayBlock.RuntimeUpdate, 0, 0)))]
    statements += [IRSet(acc, IRPureInstr(Op.Subtract, [IRGet(acc), IRConst(1)])) for _ in range(n)]
    statements.append(IRInstr(Op.DebugLog, [IRGet(acc)]))
    statements.append(IRInstr(Op.DebugLog, [IRGet(acc)]))
    return BasicBlock(statements=statements)


def _build_rtc_arm_diamond(n: int) -> BasicBlock:
    """A diamond whose true arm is an n-deep RUNTIME-CONSTANT pure chain.

    The arm chain subtracts from a head-hoisted EngineRom (PLACE_RUNTIME_CONST)
    read, so every arm value is a legal, single-use, pure, runtime-constant op --
    pre-fix it priced at cost 1 regardless of depth, converted, and emitted an
    unbounded FLAG_MUST_FOLD tree. The two-statement join keeps a real join phi
    (cfg_cleanup does not dissolve it), and both DebugLogs keep the merged value
    observable.
    """
    a = BlockPlace(TempBlock("a", 1), 0, 0)
    r = BlockPlace(TempBlock("r", 1), 0, 0)
    head = BasicBlock(
        statements=[IRSet(a, IRGet(BlockPlace(PlayBlock.EngineRom, 0, 0)))],
        test=IRGet(BlockPlace(_SEED_BLOCK, 3, 0)),
    )
    t_statements = [IRSet(r, IRGet(a))]
    t_statements += [IRSet(r, IRPureInstr(Op.Subtract, [IRGet(r), IRConst(1)])) for _ in range(n)]
    t = BasicBlock(statements=t_statements)
    f = BasicBlock(statements=[IRSet(r, IRConst(0))])
    j = BasicBlock(
        statements=[
            IRInstr(Op.DebugLog, [IRGet(r)]),
            IRInstr(Op.DebugLog, [IRPureInstr(Op.Add, [IRGet(r), IRConst(1)])]),
        ]
    )
    head.connect_to(f, 0)
    head.connect_to(t, None)
    t.connect_to(j, None)
    f.connect_to(j, None)
    return head


def _count_ops(node) -> tuple[int, int, bool, int]:
    """Return the function count, subtraction steps, logging presence, and maximum depth.

    Iterative on purpose: the emitted tree is ~1000 deep, so a recursive walk here
    would itself risk the very C-stack overflow under test.
    """
    total = 0
    subtraction_steps = 0
    has_debug_log = False
    max_depth = 0
    stack = [(node, 1)]
    while stack:
        cur, depth = stack.pop()
        if not isinstance(cur, FunctionNode):
            continue
        total += 1
        max_depth = max(max_depth, depth)
        if cur.func == Op.Subtract:
            assert len(cur.args) >= 2
            subtraction_steps += len(cur.args) - 1
        elif cur.func == Op.DebugLog:
            has_debug_log = True
        stack.extend((arg, depth + 1) for arg in cur.args)
    return total, subtraction_steps, has_debug_log, max_depth


def _interpret_deep(node, mem: dict[int, list[float]] | None = None):
    """Run the recursive interpreter on a deep node in a large-stack thread.

    Windows' ~1 MB main-thread stack (and CPython's 1000-frame default recursion
    limit) cannot hold the ~1000-deep recursive walk; a 128 MB worker thread with a
    raised limit can. ``mem`` presets memory blocks (block id -> values).
    Returns the interpreter's log.
    """
    box: dict[str, object] = {}

    def _target():
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(200000)
        try:
            it = Interpreter()
            for block, values in (mem or {}).items():
                it.blocks[block] = list(values)
            it.run(node)
            box["log"] = list(it.log)
        except BaseException as exc:  # surface the failure on the main thread
            box["error"] = exc
        finally:
            # The recursion limit is interpreter-wide (only the depth COUNTER is
            # per-thread), so restore it here or the raised limit would leak into
            # every later test in this worker process.
            sys.setrecursionlimit(old_limit)

    old_size = threading.stack_size(128 * 1024 * 1024)
    try:
        worker = threading.Thread(target=_target)
        worker.start()
        worker.join()
    finally:
        threading.stack_size(old_size)

    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["log"]


def _assert_structurally_sane(node) -> None:
    node_count, subtraction_steps, has_debug_log, max_depth = _count_ops(node)
    assert isinstance(node, FunctionNode), node
    assert subtraction_steps == _N, subtraction_steps
    assert has_debug_log
    assert 0 < node_count < 2 * _N
    # The expression cap permits 1000 levels, with a small allowance for CFG wrappers.
    assert max_depth <= 1024, max_depth


def test_debug_unssa_bounds_the_depth_of_inlined_values():
    entry = _build_chain(_N, right_nested=True)
    lowered = ir.debug_run(entry, phases=["ssa", "unssa"])
    node = cfg_to_engine_node(run_passes(lowered, MINIMAL_PASSES))
    _assert_structurally_sane(node)
    assert _interpret_deep(node) == _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES)))


def test_deep_chain_standard_lowers_emits_and_interprets():
    entry = _build_chain(_N)
    lowered = run_passes(entry, STANDARD_PASSES)  # (pre-fix: process crash here)
    node = cfg_to_engine_node(lowered)
    _assert_structurally_sane(node)

    # Semantic parity: the depth cap materializes temps mid-chain, which must not
    # change the computed value. MINIMAL bypasses treeify (shallow, iterative), so
    # it is an independent reference for the folded STANDARD result.
    ref_log = _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES)))
    std_log = _interpret_deep(node)
    assert len(std_log) == 1
    assert std_log == ref_log


def test_deep_chain_fast_lowers_emits_and_interprets():
    entry = _build_chain(_N)
    lowered = run_passes(entry, FAST_PASSES)  # (pre-fix: process crash here)
    node = cfg_to_engine_node(lowered)
    _assert_structurally_sane(node)

    ref_log = _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES)))
    fast_log = _interpret_deep(node)
    assert len(fast_log) == 1
    assert fast_log == ref_log


@pytest.mark.parametrize("level", [FAST_PASSES, STANDARD_PASSES], ids=["fast", "standard"])
def test_deep_right_nested_chain_stays_recursive_and_depth_bounded(level):
    entry = _build_chain(_N, right_nested=True)
    node = cfg_to_engine_node(run_passes(entry, level))
    _assert_structurally_sane(node)
    assert _count_ops(node)[3] > 256
    mem = {_SEED_BLOCK: [7]}
    ref_log = _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES)), mem)
    expected = 7
    for _ in range(_N):
        expected = 1 - expected
    assert _interpret_deep(node, mem) == ref_log == [expected]


@pytest.mark.parametrize("level", [FAST_PASSES, STANDARD_PASSES], ids=["fast", "standard"])
def test_deep_chain_multi_use_top_lowers_emits_and_interprets(level):
    entry = _build_multiuse_top_chain(_N)
    lowered = run_passes(entry, level, _PLAY_CFG)  # (pre-fix: process crash here)
    node = cfg_to_engine_node(lowered)
    _assert_structurally_sane(node)

    ref_log = _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES, _PLAY_CFG)))
    opt_log = _interpret_deep(node)
    assert len(opt_log) == 2
    assert opt_log == ref_log


def test_deep_runtime_constant_arm_rejected_and_pipeline_bounded():
    # The deep runtime-constant arm must NOT if-convert (its cost walk saturates
    # past the budget)...
    _cfg, conversions = lower.run_ifconv_counted(_build_rtc_arm_diamond(_N), Mode.PLAY, "updateSequential")
    assert conversions == 0
    # ...while a shallow runtime-constant arm still converts exactly as before
    # the depth bounds (below-cap decisions must be unchanged).
    _cfg, conversions = lower.run_ifconv_counted(_build_rtc_arm_diamond(40), Mode.PLAY, "updateSequential")
    assert conversions == 1

    entry = _build_rtc_arm_diamond(_N)
    lowered = run_passes(entry, STANDARD_PASSES, _PLAY_CFG)  # (pre-fix: process crash here)
    node = cfg_to_engine_node(lowered)
    _assert_structurally_sane(node)

    # Semantic parity on BOTH branch directions vs the MINIMAL reference.
    for test_value in (0.0, 1.0):
        mem = {_SEED_BLOCK: [0.0, 0.0, 0.0, test_value], _ROM_BLOCK: [7.0]}
        ref_log = _interpret_deep(cfg_to_engine_node(run_passes(entry, MINIMAL_PASSES, _PLAY_CFG)), mem)
        std_log = _interpret_deep(node, mem)
        assert len(std_log) == 2
        assert std_log == ref_log


@pytest.mark.parametrize("direct_case", [None, 0])
def test_if_conversion_counts_the_depth_of_a_shared_constant_prefix(direct_case):
    # Both halves fit alone. The direct arm uses the prefix, and the other
    # arm extends it past the cap, whichever arm the cost check visits first.
    value = BlockPlace(TempBlock("value", 1), 0)
    head = BasicBlock(
        statements=[IRSet(value, IRGet(BlockPlace(PlayBlock.EngineRom, 0)))],
        test=IRGet(BlockPlace(_SEED_BLOCK, 3)),
    )
    head.statements.extend(IRSet(value, IRPureInstr(Op.Sin, [IRGet(value)])) for _ in range(512))
    arm = BasicBlock(statements=[IRSet(value, IRPureInstr(Op.Cos, [IRGet(value)])) for _ in range(512)])
    join = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(value)]) for _ in range(2)])
    head.connect_to(join, direct_case)
    head.connect_to(arm, 0 if direct_case is None else None)
    arm.connect_to(join, None)

    _, conversions = lower.run_ifconv_counted(head, Mode.PLAY, "updateSequential")
    assert conversions == 0


def test_if_convert_walks_alone_are_depth_bounded():
    # if_convert's own _is_rtc/_arm_cost recursion used to overflow the C stack at
    # arm depth ~8000 even before any conversion decision; probe it above that.
    _cfg, conversions = lower.run_ifconv_counted(_build_rtc_arm_diamond(9000), Mode.PLAY, "updateSequential")
    assert conversions == 0
