"""SSA construction, dominators, and naive out-of-SSA.

Covers Braun SSA construction, the CHK dominators in ``analysis.pyx``, and the
naive out-of-SSA (split-all-critical-edges + parallel-copy sequentialization).
Three layers:

* structural unit tests -- inspect ``cfg_to_text`` of the ``["cfg_cleanup","ssa"]``
  and ``["...","unssa"]`` debug exports (phis, per-pred operands, UNDEF, arrays
  staying pinned, critical-edge splits, copy cycles);
* semantic parity -- interpret hand-built CFGs unoptimized (the minimal
  cfg_cleanup + allocate + emit pipeline) vs ssa->unssa->(minimal pipeline);
  identical results / logs / memory;
* corpus round-trip -- every pydori callback through cfg_cleanup->ssa->unssa then
  the standard pipeline + node emission, asserting verify() green at each stage.
"""

from __future__ import annotations

import pytest

from sonolus.backend._opt import analysis, driver, ir  # ruff: ignore[import-private-name]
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
from sonolus.backend.optimize.flow import BasicBlock, FlowEdge, cfg_to_text, traverse_cfg_reverse_postorder
from sonolus.backend.place import BlockPlace, TempBlock
from sonolus.script.internal.context import ReadOnlyMemory
from tests.backend._corpus import MODE_SETUP, iter_callbacks

# ---------------------------------------------------------------------------
# CFG-building helpers.
# ---------------------------------------------------------------------------


def _sc(name: str) -> BlockPlace:
    return BlockPlace(TempBlock(name, 1), 0, 0)


def _ssa_text(cfg: BasicBlock, mode=None, cb=None) -> str:
    return cfg_to_text(ir.debug_run(cfg, mode, cb, phases=["cfg_cleanup", "ssa"]))


def _unssa_cfg(cfg: BasicBlock, mode=None, cb=None) -> BasicBlock:
    return ir.debug_run(cfg, mode, cb, phases=["cfg_cleanup", "ssa", "unssa"])


def _interp(cfg: BasicBlock, level=MINIMAL_PASSES, mode=None, cb=None, rom=None) -> Interpreter:
    """Run the pipeline, emit, and interpret; returns the Interpreter."""
    opt = run_passes(cfg, level, OptimizerConfig(mode=mode, callback=cb))
    node = cfg_to_engine_node(opt)
    it = Interpreter()
    it.blocks[3000] = list(rom) if rom is not None else list(ReadOnlyMemory().values)
    it.run(node)
    return it


def _observable_memory(it: Interpreter) -> dict:
    # Block 10000 is temp scratch memory (allocation detail, legitimately differs);
    # block 3000 is the constant ROM input (unchanged, and holds NaN which breaks
    # dict equality). Compare only the real memory the program writes.
    return {b: v for b, v in it.blocks.items() if b not in {10000, 3000}}


def _assert_semantics_preserved(build, mode=None, cb=None, rom=None):
    """Interpret original vs ssa->unssa; identical log + observable memory."""
    orig = _interp(build(), mode=mode, cb=cb, rom=rom)
    rt = _interp(_unssa_cfg(build(), mode, cb), mode=mode, cb=cb, rom=rom)
    assert orig.log == rt.log, f"log mismatch: {orig.log} vs {rt.log}"
    assert _observable_memory(orig) == _observable_memory(rt), "observable memory mismatch"
    return orig, rt


# ---------------------------------------------------------------------------
# Dominators (analysis.pyx).
# ---------------------------------------------------------------------------


def test_dominators_diamond():
    b0 = BasicBlock(test=IRGet(_sc("c")))
    b1, b2, b3 = BasicBlock(), BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("c"), IRConst(1))]
    b0.connect_to(b2, 0)
    b0.connect_to(b1, None)
    b1.connect_to(b3, None)
    b2.connect_to(b3, None)
    d = analysis.dominators_debug(b0)
    # Every block's idom is the entry (the join has two preds).
    assert d["idom"] == {0: 0, 1: 0, 2: 0, 3: 0}
    dom = d["dominates"]
    assert dom(0, 3)
    assert dom(0, 1)
    assert dom(0, 0)
    assert not dom(1, 3)
    assert not dom(3, 0)


def test_dominators_loop_chain():
    # 0 -> 1 -> 2 (2 loops to 1, exits to 3): idom(2)=1, idom(3)=2.
    b0, b1, b2, b3 = BasicBlock(), BasicBlock(), BasicBlock(), BasicBlock()
    b0.connect_to(b1, None)
    b1.statements = [IRSet(_sc("i"), IRConst(0))]
    b1.connect_to(b2, None)
    b2.test = IRGet(_sc("i"))
    b2.connect_to(b1, 0)
    b2.connect_to(b3, None)
    d = analysis.dominators_debug(b0)
    assert d["idom"][1] == 0
    assert d["idom"][2] == 1
    assert d["idom"][3] == 2
    assert d["dominates"](1, 3)
    assert not d["dominates"](2, 1)


def test_dominator_queries_validate_block_ids():
    for query in (analysis._dominators_for_verify(ir.Func()), analysis.Dominators().dominates_q):
        with pytest.raises(IndexError):
            query(0, 0)

    entry = BasicBlock()
    for query in (analysis._dominators_for_verify(ir.marshal_in(entry)), analysis.dominators_debug(entry)["dominates"]):
        for invalid in (-1, 1):
            with pytest.raises(IndexError):
                query(invalid, 0)
            with pytest.raises(IndexError):
                query(0, invalid)


# ---------------------------------------------------------------------------
# SSA construction -- structural.
# ---------------------------------------------------------------------------


def test_straight_line_no_phis():
    b0 = BasicBlock()
    b0.statements = [
        IRSet(_sc("a"), IRConst(1)),
        IRSet(_sc("b"), IRPureInstr(Op.Add, [IRGet(_sc("a")), IRConst(2)])),
        IRInstr(Op.DebugLog, [IRGet(_sc("b"))]),
    ]
    text = _ssa_text(b0)
    assert "phi" not in text
    assert "1 + 2" in text  # a=1 dissolves (inlined into the Add); b materialized


def _diamond(v_true=10, v_false=20, sel=1):
    b0 = BasicBlock(test=IRGet(_sc("c")))
    b1, b2, b3 = BasicBlock(), BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("c"), IRConst(sel))]
    b1.statements = [IRSet(_sc("x"), IRConst(v_true))]
    b2.statements = [IRSet(_sc("x"), IRConst(v_false))]
    # two statements so cfg_cleanup won't tail-duplicate the join (which would
    # eliminate the merge / phi).
    b3.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("x"))]), IRInstr(Op.DebugPause, [IRGet(_sc("x"))])]
    b0.connect_to(b2, 0)
    b0.connect_to(b1, None)
    b1.connect_to(b3, None)
    b2.connect_to(b3, None)
    return b0


def test_diamond_one_phi_per_pred_operands():
    text = _ssa_text(_diamond())
    assert text.count("phi(") == 1
    # per-pred operands: true block feeds 10, false block feeds 20 (order-agnostic).
    assert ": 10" in text
    assert ": 20" in text


def test_diamond_semantics():
    _assert_semantics_preserved(lambda: _diamond(sel=1))  # true branch
    _assert_semantics_preserved(lambda: _diamond(sel=0))  # false branch


@pytest.mark.parametrize(("selector", "expected"), [(1, [10, 11]), (0, [20, 21])])
def test_current_definition_map_distinguishes_temps_and_blocks(selector, expected):
    entry = BasicBlock(test=IRGet(_sc("selector")))
    true_block, false_block, join = BasicBlock(), BasicBlock(), BasicBlock()
    entry.statements = [IRSet(_sc("selector"), IRConst(selector))]
    true_block.statements = [IRSet(_sc("x"), IRConst(10)), IRSet(_sc("y"), IRConst(11))]
    false_block.statements = [IRSet(_sc("x"), IRConst(20)), IRSet(_sc("y"), IRConst(21))]
    join.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("x"))]), IRInstr(Op.DebugLog, [IRGet(_sc("y"))])]
    entry.connect_to(false_block, 0)
    entry.connect_to(true_block, None)
    true_block.connect_to(join, None)
    false_block.connect_to(join, None)

    original, _ = _assert_semantics_preserved(lambda: entry)
    assert original.log == expected
    assert _ssa_text(entry).count("phi(") == 2


def _loop():
    b0, head, ex = BasicBlock(), BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("i"), IRConst(0))]
    b0.connect_to(head, None)
    head.statements = [IRSet(_sc("i"), IRPureInstr(Op.Add, [IRGet(_sc("i")), IRConst(1)]))]
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("i")), IRConst(10)])
    head.connect_to(head, None)
    head.connect_to(ex, 0)
    ex.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("i"))]), IRInstr(Op.DebugPause, [IRGet(_sc("i"))])]
    return b0


def test_loop_back_edge_phi():
    text = _ssa_text(_loop())
    # A loop-header phi merges the preheader value and the back-edge value.
    assert "phi(" in text


def test_loop_semantics():
    orig, _ = _assert_semantics_preserved(_loop)
    assert orig.log == [10]  # loop runs until i == 10 (DebugPause does not log)


def _nested_loops():
    # for i in 0..2: for j in 0..2: acc += 1 ; log acc
    entry, outer, inner, after_inner, ex = (BasicBlock() for _ in range(5))
    entry.statements = [IRSet(_sc("i"), IRConst(0)), IRSet(_sc("acc"), IRConst(0))]
    entry.connect_to(outer, None)
    outer.test = IRPureInstr(Op.Less, [IRGet(_sc("i")), IRConst(3)])
    outer.statements = [IRSet(_sc("j"), IRConst(0))]
    outer.connect_to(inner, None)  # cond None -> true edge is default here
    outer.connect_to(ex, 0)
    inner.test = IRPureInstr(Op.Less, [IRGet(_sc("j")), IRConst(3)])
    inner.statements = [
        IRSet(_sc("acc"), IRPureInstr(Op.Add, [IRGet(_sc("acc")), IRConst(1)])),
        IRSet(_sc("j"), IRPureInstr(Op.Add, [IRGet(_sc("j")), IRConst(1)])),
    ]
    inner.connect_to(inner, None)
    inner.connect_to(after_inner, 0)
    after_inner.statements = [IRSet(_sc("i"), IRPureInstr(Op.Add, [IRGet(_sc("i")), IRConst(1)]))]
    after_inner.connect_to(outer, None)
    ex.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("acc"))])]
    return entry


def test_nested_loops_semantics():
    orig, _ = _assert_semantics_preserved(_nested_loops)
    assert orig.log == [9]  # 3 * 3 increments


# ---------------------------------------------------------------------------
# UNDEF handling.
# ---------------------------------------------------------------------------


def test_undef_read_of_never_written_scalar():
    b0 = BasicBlock()
    b0.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("u"))])]
    text = _ssa_text(b0)
    assert "undef" in text


@pytest.mark.parametrize("padding", [31, 63, 127, 257, 1023])
def test_late_undef_after_value_growth_preserves_semantics(padding):
    def build():
        entry = BasicBlock(test=IRGet(BlockPlace(9000, 0)))
        exit_block = BasicBlock()
        entry.statements = [IRInstr(Op.DebugLog, [IRConst(i)]) for i in range(padding)]
        entry.statements.append(IRInstr(Op.DebugLog, [IRGet(_sc("unwritten"))]))
        # The test interpreter initializes unwritten memory to -1.
        entry.connect_to(exit_block, -1)
        entry.connect_to(entry, None)
        return entry

    _assert_entry_is_loop_header(build)
    original, roundtrip = _assert_semantics_preserved(build)
    assert original.log == [*range(padding), -1]
    assert roundtrip.log == original.log


def test_phi_undef_v_collapses_to_v():
    # u written on one path only; the merge phi(UNDEF, 7) collapses to 7 once the
    # dead undef path is pruned. build_ssa deliberately KEEPS phi(UNDEF, v) (the
    # provably-dead collapse is unsound at construction time -- see
    # midend._try_remove_trivial); the collapse is SCCP's job, via edge
    # executability: here c == 1 never takes the cond-0 edge, so that (undef)
    # incoming edge is dead and the phi reduces to 7.
    b0 = BasicBlock(test=IRGet(_sc("c")))
    b1, b3 = BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("c"), IRConst(1))]
    b1.statements = [IRSet(_sc("u"), IRConst(7))]
    b3.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("u"))]), IRInstr(Op.DebugPause, [IRGet(_sc("u"))])]
    b0.connect_to(b3, 0)  # skips b1 -> u undefined on this edge
    b0.connect_to(b1, None)
    b1.connect_to(b3, None)
    # After SSA the phi is present (kept); after SCCP the dead undef edge is
    # pruned and the phi collapses to 7.
    assert "phi(" in _ssa_text(b0)
    text = cfg_to_text(ir.debug_run(b0, phases=["cfg_cleanup", "ssa", "sccp", "dce"]))
    assert "phi" not in text
    assert "7" in text


# ---------------------------------------------------------------------------
# The CFG entry block as a loop header (the entry path carries no edge).
# ---------------------------------------------------------------------------


def _entry_header_cycle():
    """A loop header that is also the CFG entry block, carrying a value the entry path never writes.

    cfg_cleanup elides the empty leading block, so ``head`` becomes the entry block and its only
    incoming EDGE is the back edge: nothing in the CFG represents the path that fell in from
    outside. The header merge for ``c`` is therefore phi(UNDEF, back-edge value), and the body's
    write depends on the header's read, so dropping the UNDEF operand leaves a value-graph cycle.
    """
    entry, head, body, ex = BasicBlock(), BasicBlock(), BasicBlock(), BasicBlock()
    entry.connect_to(head, None)
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("c")), IRConst(4)])
    head.connect_to(body, None)
    head.connect_to(ex, 0)
    body.statements = [IRSet(_sc("c"), IRPureInstr(Op.Add, [IRGet(_sc("c")), IRConst(1)]))]
    body.connect_to(head, None)
    ex.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("c"))]), IRInstr(Op.DebugPause, [IRGet(_sc("c"))])]
    return entry


def _entry_header_fold():
    """The same shape with a body write that does NOT depend on the header read (``c := 5``).

    No cycle, so nothing crashes: dropping the UNDEF operand instead makes the header test read
    the body's constant on the first iteration too, silently deleting either the body or the
    loop exit.
    """
    entry, head, body, ex = BasicBlock(), BasicBlock(), BasicBlock(), BasicBlock()
    entry.connect_to(head, None)
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("c")), IRConst(4)])
    head.connect_to(body, None)
    head.connect_to(ex, 0)
    body.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("c"))]), IRSet(_sc("c"), IRConst(5))]
    body.connect_to(head, None)
    ex.statements = [IRInstr(Op.DebugPause, [IRConst(0)])]
    return entry


def _assert_entry_is_loop_header(build):
    # Precondition of both shapes below: without it they are ordinary preheader loops and
    # pin nothing. cfg_cleanup must leave the loop header as the entry block.
    cleaned = ir.debug_run(build(), phases=["cfg_cleanup"])
    assert cleaned.incoming, "expected cfg_cleanup to leave the loop header as the entry block"


def _levels_agree(build):
    # MINIMAL bypasses the mid-end, so it is the reference for what the shape means.
    base = _interp(build(), MINIMAL_PASSES)
    for level in (FAST_PASSES, STANDARD_PASSES):
        assert _interp(build(), level).log == base.log
    return base


def test_entry_header_phi_keeps_undef_operand():
    _assert_entry_is_loop_header(_entry_header_cycle)
    text = _ssa_text(_entry_header_cycle())
    # The header merge survives with its entry-path operand: collapsing it to the back-edge
    # value alone drops the entry path and leaves a def-before-use arena.
    assert text.count("phi(") == 1
    line = next(line for line in text.splitlines() if "phi(" in line)
    # Operands print labelled by predecessor block id, and 0 is the pre-header edge _compact
    # prepends, so this pins the UNDEF as the entry path's operand AND as the first one.
    assert "phi(0: undef" in line


def test_entry_header_cycle_semantics():
    _assert_entry_is_loop_header(_entry_header_cycle)
    orig, _ = _assert_semantics_preserved(_entry_header_cycle)
    # c starts at the never-written slot's value (below 4), so the loop runs until c == 4.
    assert orig.log == [4]
    assert _levels_agree(_entry_header_cycle).log == [4]


def _entry_header_two_back_edges():
    """An entry-block loop header reached by two back edges that add different amounts.

    The header phi has one operand per back edge plus the entry path's, so a mis-ordered
    operand <-> edge mapping picks up the wrong increment and changes the result.
    """
    entry, head, split, up3, up1, ex = (BasicBlock() for _ in range(6))
    entry.connect_to(head, None)
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("c")), IRConst(4)])
    head.connect_to(split, None)
    head.connect_to(ex, 0)
    split.test = IRPureInstr(Op.Less, [IRGet(_sc("c")), IRConst(0)])
    split.connect_to(up3, None)
    split.connect_to(up1, 0)
    up3.statements = [IRSet(_sc("c"), IRPureInstr(Op.Add, [IRGet(_sc("c")), IRConst(3)]))]
    up1.statements = [IRSet(_sc("c"), IRPureInstr(Op.Add, [IRGet(_sc("c")), IRConst(1)]))]
    up3.connect_to(head, None)
    up1.connect_to(head, None)
    ex.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("c"))]), IRInstr(Op.DebugPause, [IRGet(_sc("c"))])]
    return entry


def test_entry_header_two_back_edges_phi_operands():
    _assert_entry_is_loop_header(_entry_header_two_back_edges)
    text = _ssa_text(_entry_header_two_back_edges())
    assert text.count("phi(") == 1
    line = next(line for line in text.splitlines() if "phi(" in line)
    # One operand per back edge plus the entry path's UNDEF, which _drain puts first so it
    # pairs with the index-0 pre-header edge _compact prepends.
    assert "phi(0: undef" in line
    assert line.count(": v.") == 2


def test_entry_header_two_back_edges_semantics():
    _assert_entry_is_loop_header(_entry_header_two_back_edges)
    orig, _ = _assert_semantics_preserved(_entry_header_two_back_edges)
    assert orig.log == [4]
    assert _levels_agree(_entry_header_two_back_edges).log == [4]


def test_entry_header_fold_semantics():
    _assert_entry_is_loop_header(_entry_header_fold)
    orig, _ = _assert_semantics_preserved(_entry_header_fold)
    assert len(orig.log) == 1  # the body runs once: it logs c, then c := 5 fails the test
    # Repeated builds in one process: the malformed arena made the mid-end's choice of which
    # block to delete depend on how many CFGs had been built before it.
    for _ in range(4):
        assert _levels_agree(_entry_header_fold).log == orig.log


# ---------------------------------------------------------------------------
# Trivial-phi chain collapse.
# ---------------------------------------------------------------------------


def _loop_invariant_read():
    # k is set before the loop and only READ (never modified) inside it. Braun
    # speculatively creates a header phi for k, then finds it trivial
    # (phi(42, self)) and removes it -- the transitive trivial-phi collapse. n is
    # the genuine loop-carried variable (its phi survives).
    b0, head, body, ex = BasicBlock(), BasicBlock(), BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("k"), IRConst(42)), IRSet(_sc("n"), IRConst(0))]
    b0.connect_to(head, None)
    head.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("k"))])]
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("n")), IRConst(3)])
    head.connect_to(body, None)
    head.connect_to(ex, 0)
    body.statements = [IRSet(_sc("n"), IRPureInstr(Op.Add, [IRGet(_sc("n")), IRConst(1)]))]
    body.connect_to(head, None)
    return b0


def test_trivial_phi_chain_collapses():
    text = _ssa_text(_loop_invariant_read())
    # k's speculative header phi is trivial and removed; only n's phi survives.
    assert text.count("phi(") == 1
    orig, _ = _assert_semantics_preserved(_loop_invariant_read)
    assert orig.log == [42, 42, 42, 42]  # logged each of n = 0,1,2,3


# ---------------------------------------------------------------------------
# Arrays / size-0 stay pinned memory ops (never promoted to values).
# ---------------------------------------------------------------------------


def test_array_not_promoted():
    arr = TempBlock("g", 4)
    b0 = BasicBlock()
    b0.statements = [
        IRSet(BlockPlace(arr, 0, 0), IRConst(5)),
        IRSet(_sc("o"), IRGet(BlockPlace(arr, 1, 0))),
        IRInstr(Op.DebugLog, [IRGet(_sc("o"))]),
    ]
    text = _ssa_text(b0)
    # array reads/writes remain explicit g[..] memory ops.
    assert "g[0]" in text
    assert "g[1]" in text


def test_size0_not_promoted():
    z = TempBlock("z", 0)
    b0 = BasicBlock()
    b0.statements = [
        IRSet(BlockPlace(z, 0, 0), IRConst(3)),
        IRInstr(Op.DebugLog, [IRGet(BlockPlace(z, 0, 0))]),
    ]
    text = _ssa_text(b0)
    # size-0 placeholder access stays as a pinned z[..] memory op.
    assert "z" in text


def test_array_semantics():
    def build():
        arr = TempBlock("g", 4)
        b0, b1 = BasicBlock(), BasicBlock()
        b0.statements = [
            IRSet(BlockPlace(arr, 0, 0), IRConst(11)),
            IRSet(BlockPlace(arr, 1, 0), IRConst(22)),
            IRSet(BlockPlace(500, 0, 0), IRGet(BlockPlace(arr, 0, 0))),
            IRSet(BlockPlace(500, 1, 0), IRGet(BlockPlace(arr, 1, 0))),
        ]
        b0.connect_to(b1, None)
        return b0

    orig, _ = _assert_semantics_preserved(build)
    assert orig.blocks[500][:2] == [11, 22]


# ---------------------------------------------------------------------------
# Parallel edges with equal operands (per-pred normalization on export).
# ---------------------------------------------------------------------------


def test_parallel_edges_equal_operands():
    # b0 reaches the merge via two parallel value edges (cond 0 and 1); b1 reaches
    # it too. The merge phi has 3 per-edge operands but the two from b0 are EQUAL,
    # so the per-pred export normalizes to {b0: .., b1: ..} without error.
    entry = BasicBlock(test=IRGet(_sc("sel")))
    b0, b1, merge = BasicBlock(), BasicBlock(), BasicBlock()
    entry.statements = [IRSet(_sc("sel"), IRConst(0))]
    entry.connect_to(b0, 0)
    entry.connect_to(b1, None)
    b0.statements = [IRSet(_sc("x"), IRConst(10))]
    b0.test = IRGet(_sc("sel"))
    b0.connect_to(merge, 0)
    b0.connect_to(merge, 1)  # parallel edge to the same target
    b1.statements = [IRSet(_sc("x"), IRConst(20))]
    b1.connect_to(merge, None)
    merge.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("x"))]), IRInstr(Op.DebugPause, [IRGet(_sc("x"))])]
    # Must not raise "unequal operands"; a phi merging b0 and b1 survives.
    text = _ssa_text(entry)
    assert "phi(" in text


def test_phi_with_32768_incoming_edges():
    switch = BasicBlock(statements=[IRSet(_sc("x"), IRConst(1))], test=IRGet(BlockPlace(500, 0)))
    other = BasicBlock(statements=[IRSet(_sc("x"), IRConst(2))])
    join = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(_sc("x"))])])
    switch.connect_to(other)
    other.connect_to(join)
    # The labels are distinct, so skip connect_to's duplicate scan.
    for label in range(32767):
        edge = FlowEdge(switch, join, label)
        switch.outgoing.add(edge)
        join.incoming.add(edge)

    func = driver._phase_ssa(ir.marshal_in(switch))
    func.verify()
    assert func.stats()["phis"] == 1


def test_parallel_edges_nan_operands_export():
    # The two parallel edges from b0 carry a NaN const. The export compares arena
    # value ids (not exported IRConst objects, since NaN != NaN), so the
    # equal-operand check does not spuriously raise; the two b0 edges collapse to
    # one per-pred entry.
    nan = float("nan")
    entry = BasicBlock(test=IRGet(_sc("sel")))
    b0, b1, merge = BasicBlock(), BasicBlock(), BasicBlock()
    entry.statements = [IRSet(_sc("sel"), IRConst(0))]
    entry.connect_to(b0, 0)
    entry.connect_to(b1, None)
    b0.statements = [IRSet(_sc("x"), IRConst(nan))]
    b0.test = IRGet(_sc("sel"))
    b0.connect_to(merge, 0)
    b0.connect_to(merge, 1)  # parallel edge to the same target, both carrying NaN
    b1.statements = [IRSet(_sc("x"), IRConst(1.0))]
    b1.connect_to(merge, None)
    merge.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("x"))]), IRInstr(Op.DebugPause, [IRGet(_sc("x"))])]
    text = _ssa_text(entry)  # must not raise on the NaN parallel operands
    assert "phi(" in text
    assert "nan" in text.lower()


# ---------------------------------------------------------------------------
# Out-of-SSA: critical-edge splitting + copy-cycle sequentialization.
# ---------------------------------------------------------------------------


def test_critical_edge_split_creates_block():
    # entry has 2 successors and the loop header has 2 preds -> the entry->header
    # edge is critical, so out-of-SSA inserts a split block for its phi copies.
    lowered = _unssa_cfg(_loop())
    orig_blocks = len(list(traverse_cfg_reverse_postorder(ir.debug_run(_loop(), phases=["cfg_cleanup", "ssa"]))))
    new_blocks = len(list(traverse_cfg_reverse_postorder(lowered)))
    assert new_blocks > orig_blocks  # split blocks were inserted


def test_only_repeated_switch_labels_share_phi_copy_blocks():
    entry = BasicBlock(test=IRGet(BlockPlace(500, 0)))
    switch = BasicBlock(statements=[IRSet(_sc("x"), IRConst(10))], test=IRGet(BlockPlace(500, 1)))
    other = BasicBlock(statements=[IRSet(_sc("x"), IRConst(20))])
    join = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(_sc("x"))])])
    entry.connect_to(switch, 0)
    entry.connect_to(other, None)
    other.connect_to(join, None)
    switch.connect_to(BasicBlock(), 1)
    # The arena accepts repeated labels with the same destination.
    # Bypass connect_to and cleanup so they reach the edge splitter.
    for label in (0, -0.0, 2, None, None):
        edge = FlowEdge(switch, join, label)
        switch.outgoing.add(edge)
        join.incoming.add(edge)

    lowered = ir.debug_run(entry, phases=["ssa", "unssa"])
    (dispatch,) = [edge.dst for edge in lowered.outgoing if edge.cond == 0]
    assert len(dispatch.outgoing) == 6
    for label in (0, None):
        assert len({edge.dst for edge in dispatch.outgoing if edge.cond == label}) == 1
    assert len({edge.dst for edge in dispatch.outgoing}) == 4


def _swap_loop():
    b0, head, ex = BasicBlock(), BasicBlock(), BasicBlock()
    b0.statements = [IRSet(_sc("a"), IRConst(1)), IRSet(_sc("b"), IRConst(2)), IRSet(_sc("n"), IRConst(0))]
    b0.connect_to(head, None)
    head.statements = [
        IRSet(_sc("t"), IRGet(_sc("a"))),
        IRSet(_sc("a"), IRGet(_sc("b"))),
        IRSet(_sc("b"), IRGet(_sc("t"))),
        IRSet(_sc("n"), IRPureInstr(Op.Add, [IRGet(_sc("n")), IRConst(1)])),
    ]
    head.test = IRPureInstr(Op.Less, [IRGet(_sc("n")), IRConst(3)])
    head.connect_to(head, None)
    head.connect_to(ex, 0)
    ex.statements = [IRInstr(Op.DebugLog, [IRGet(_sc("a"))]), IRInstr(Op.DebugLog, [IRGet(_sc("b"))])]
    return b0


def test_swap_phi_cycle_sequentialized():
    # a<->b swap each iteration produces mutually-referencing phis; out-of-SSA
    # must break the copy cycle with a fresh temp, preserving semantics.
    text = _ssa_text(_swap_loop())
    assert text.count("phi(") >= 2  # a, b (and n) phis
    orig, _ = _assert_semantics_preserved(_swap_loop)
    assert orig.log == [2, 1]  # 3 swaps: a,b end as 2,1


def test_ssa_after_splitting_both_incoming_loop_edges():
    # Both entry and latch branch. The split on the entry edge becomes
    # the header's immediate dominator and must precede it in the arena.
    entry = _swap_loop()
    entry.test = IRConst(1)
    entry.connect_to(BasicBlock(), 0)
    lowered = ir.debug_run(entry, phases=["ssa", "unssa", "ssa", "unssa"])
    assert _interp(lowered).log == [2, 1]


def test_ssa_after_splitting_the_only_surviving_phi_edge():
    # The second test repeats a case. Removing it leaves one incoming
    # edge, whose split block defines the constant used at the join.
    x, result = _sc("x"), _sc("result")
    source = BlockPlace(500, 0)
    entry = BasicBlock(
        statements=[IRSet(source, IRConst(1)), IRSet(x, IRGet(source)), IRSet(result, IRConst(7))],
        test=IRPureInstr(Op.Equal, [IRGet(x), IRConst(1)]),
    )
    other = BasicBlock(
        statements=[IRSet(result, IRConst(8))],
        test=IRPureInstr(Op.Equal, [IRGet(x), IRConst(1)]),
    )
    join = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(result)])])
    entry.connect_to(join, None)
    entry.connect_to(other, 0)
    other.connect_to(join, None)
    other.connect_to(BasicBlock(), 0)

    lowered = ir.debug_run(entry, phases=["ssa", "rewrite_switch", "unssa", "ssa", "unssa"])
    assert _interp(lowered).log == [7]


# ---------------------------------------------------------------------------
# SSA-form export inspection + determinism.
# ---------------------------------------------------------------------------


def test_ssa_export_is_inspectable():
    text = _ssa_text(_diamond())
    assert ":= phi(" in text  # BasicBlock.phis rendered by cfg_to_text
    assert "goto" in text


def test_determinism_byte_identical():
    for build in (_loop, _diamond, _swap_loop, _nested_loops):
        t1 = cfg_to_text(_unssa_cfg(build()))
        t2 = cfg_to_text(_unssa_cfg(build()))
        assert t1 == t2, "out-of-SSA export is not deterministic"
        s1 = _ssa_text(build())
        s2 = _ssa_text(build())
        assert s1 == s2, "SSA export is not deterministic"


# ---------------------------------------------------------------------------
# Full pydori corpus round-trip.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(MODE_SETUP))
def test_corpus_ssa_unssa_roundtrip(mode: Mode):
    """Round-trip every pydori callback through cfg_cleanup->ssa->unssa.

    verify() runs after each phase; the standard pipeline + node emission on the
    lowered CFG must then succeed.
    """
    count = 0
    for _label, cbname, factory in iter_callbacks(mode):
        cfg = factory()
        # verify() runs inside debug_run after each phase (ssa: SSA-form checks;
        # unssa: non-SSA checks). A failure raises here.
        lowered = ir.debug_run(cfg, mode, cbname, phases=["cfg_cleanup", "ssa", "unssa"])
        opt = run_passes(lowered, STANDARD_PASSES, OptimizerConfig(mode=mode, callback=cbname))
        node = cfg_to_engine_node(opt)
        assert isinstance(node, FunctionNode)  # Block(JumpLoop(...))
        count += 1
    assert count > 0


def _late_alias_nested_loops() -> BasicBlock:
    """Build nested loops whose inner invariant phi aliases an outer phi before that outer phi is removed."""
    entry, outer, inner, outer_latch, exit_ = (BasicBlock() for _ in range(5))
    entry.statements = [
        IRSet(_sc("k"), IRConst(42)),
        IRSet(_sc("i"), IRConst(0)),
        IRSet(_sc("acc"), IRConst(0)),
    ]
    entry.connect_to(outer)

    # Two roots keep cfg_cleanup from tail-duplicating this header into the latch,
    # preserving the distinct-header sealing order this test requires.
    outer.statements = [
        IRSet(_sc("j"), IRConst(0)),
        IRInstr(Op.DebugPause, [IRConst(77)]),
    ]
    outer.test = IRPureInstr(Op.Less, [IRGet(_sc("i")), IRConst(3)])
    outer.connect_to(exit_, 0)
    outer.connect_to(inner)

    inner.statements = [
        IRInstr(Op.DebugLog, [IRGet(_sc("k"))]),
        IRSet(_sc("acc"), IRPureInstr(Op.Add, [IRGet(_sc("acc")), IRConst(1)])),
        IRSet(_sc("j"), IRPureInstr(Op.Add, [IRGet(_sc("j")), IRConst(1)])),
    ]
    inner.test = IRPureInstr(Op.Less, [IRGet(_sc("j")), IRConst(3)])
    inner.connect_to(outer_latch, 0)
    inner.connect_to(inner)

    # Two roots keep cfg_cleanup from tail-duplicating the latch into the inner
    # exit edge. The distinct late predecessor is what delays sealing `outer`.
    outer_latch.statements = [
        IRSet(_sc("i"), IRPureInstr(Op.Add, [IRGet(_sc("i")), IRConst(1)])),
        IRInstr(Op.DebugPause, [IRConst(88)]),
    ]
    outer_latch.connect_to(outer)

    exit_.statements = [
        IRInstr(Op.DebugLog, [IRGet(_sc("acc"))]),
        IRInstr(Op.DebugPause, [IRConst(99)]),
    ]
    return entry


def _assert_cleaned_shape_for_late_alias() -> None:
    """Pin the sealing order that creates inner_phi -> outer_phi -> 42."""
    cleaned = ir.debug_run(_late_alias_nested_loops(), phases=["cfg_cleanup"])
    blocks = list(traverse_cfg_reverse_postorder(cleaned))
    order = {block: index for index, block in enumerate(blocks)}

    inner_headers = [block for block in blocks if any(edge.dst is block for edge in block.outgoing)]
    assert len(inner_headers) == 1
    inner = inner_headers[0]
    (outer_latch,) = {edge.dst for edge in inner.outgoing if edge.dst is not inner}
    (outer,) = {edge.dst for edge in outer_latch.outgoing}

    assert outer is not inner
    assert {edge.src for edge in inner.incoming} == {outer, inner}
    assert cleaned is not outer
    assert {edge.src for edge in outer.incoming} == {cleaned, outer_latch}
    assert any(edge.dst is inner for edge in outer.outgoing)
    assert order[outer] < order[inner] < order[outer_latch]


def test_trivial_phi_resolves_through_target_eliminated_later():
    _assert_cleaned_shape_for_late_alias()

    ssa = ir.debug_run(_late_alias_nested_loops(), phases=["cfg_cleanup", "ssa"])
    phi_lines = [line for line in cfg_to_text(ssa).splitlines() if "phi(" in line]
    assert phi_lines  # i, j, and acc are genuinely loop-carried.
    assert all(": 42" not in line for line in phi_lines)  # Both invariant k phis were removed.

    original, roundtrip = _assert_semantics_preserved(_late_alias_nested_loops)
    expected_log = [42] * 9 + [9]
    assert original.log == expected_log
    assert roundtrip.log == expected_log


def test_deferred_loop_reads_preserve_phi_order_at_preceding_join():
    # Do not look through the open header for x even though only y is
    # loop-carried. Both join reads are deferred until the latch fills.
    x, y = _sc("x"), _sc("y")
    entry = BasicBlock(test=IRGet(BlockPlace(500, 0)))
    left = BasicBlock(statements=[IRSet(x, IRConst(10)), IRSet(y, IRConst(2))])
    right = BasicBlock(statements=[IRSet(x, IRConst(20)), IRSet(y, IRConst(3))])
    join = BasicBlock()
    header = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(p)]) for p in (y, x)], test=IRGet(y))
    latch = BasicBlock(statements=[IRSet(y, IRPureInstr(Op.Subtract, [IRGet(y), IRConst(1)]))])
    entry.connect_to(left, None)
    entry.connect_to(right, 0)
    left.connect_to(join, None)
    right.connect_to(join, None)
    join.connect_to(header, None)
    header.connect_to(latch, None)
    header.connect_to(BasicBlock(), 0)
    latch.connect_to(header, None)

    text = cfg_to_text(ir.debug_run(entry, phases=["ssa"]))
    first, second, carried = [line.strip() for line in text.splitlines() if "phi(" in line]
    assert first.startswith("y.")
    assert second.startswith("x.")
    assert carried.startswith("y.")


def test_two_entry_cycle_keeps_independent_header_phis():
    # A backwards edge need not be a natural-loop backedge. Neither
    # header dominates the other and both see the definition from entry.
    x = _sc("x")
    entry = BasicBlock(statements=[IRSet(x, IRConst(7))], test=IRGet(BlockPlace(500, 0)))
    left = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(x)])], test=IRGet(BlockPlace(500, 1)))
    right = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(x)])], test=IRGet(BlockPlace(500, 2)))
    end = BasicBlock()
    entry.connect_to(left, None)
    entry.connect_to(right, 0)
    left.connect_to(right, None)
    left.connect_to(end, 0)
    right.connect_to(left, None)
    right.connect_to(end, 0)

    text = cfg_to_text(ir.debug_run(entry, phases=["ssa"]))
    assert text.count("phi(0: 7,") == 2


def test_trivial_phi_rechecks_its_own_replacement():
    # Reading x after the loop creates a join phi whose operands both
    # resolve to the header phi. The header now merges 7 with itself,
    # so it too must disappear. Only the loop counter needs a phi.
    x, i = _sc("x"), _sc("i")
    entry = BasicBlock(statements=[IRSet(x, IRConst(7)), IRSet(i, IRConst(0))])
    header = BasicBlock(test=IRGet(BlockPlace(500, 1)))
    left = BasicBlock(test=IRGet(BlockPlace(500, 3)))
    right = BasicBlock()
    join = BasicBlock(
        statements=[IRSet(i, IRPureInstr(Op.Add, [IRGet(i), IRConst(1)]))],
        test=IRPureInstr(Op.Less, [IRGet(i), IRConst(3)]),
    )
    end = BasicBlock(statements=[IRInstr(Op.DebugLog, [IRGet(p)]) for p in (x, i)])
    entry.connect_to(header, None)
    header.connect_to(left, 0)
    header.connect_to(right, None)
    left.connect_to(join, 0)
    left.connect_to(left, None)
    right.connect_to(join, None)
    join.connect_to(header, None)
    join.connect_to(end, 0)

    text = cfg_to_text(ir.debug_run(entry, phases=["ssa"]))
    assert text.count("phi(") == 1
    assert "DebugLog(7)" in text
