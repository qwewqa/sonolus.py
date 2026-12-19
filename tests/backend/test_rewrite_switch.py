"""rewrite_switch tests.

Covers the two rewrite steps:

* ``ifs_to_switch`` -- a two-way block ``{VALUE 0 -> false, NONE -> true}`` whose
  test is ``Equal(x, C)`` (C an OPX_CONST) becomes ``test = x`` with the true edge
  carrying ``cond = C`` and the false edge becoming the NONE default;
* ``combine_blocks`` -- while the default target is an empty single-pred block with
  the SAME test, splice its cases up (dropping duplicate conds) and let it die.

Also covers the standard-mid-end integration (this pass + LICM run inside
``midend_standard``), the downstream ``normalize_switch`` interaction that turns an
arithmetic-progression switch into ``SwitchIntegerWithDefault`` (and the f32 guard that
declines the case sets it would misdispatch), the full pydori corpus, and the random-CFG
differential property vs the MINIMAL reference.

Layers mirror test_licm.py: structural SSA-text checks, semantic interpretation,
and corpus/random coverage of the shared ``midend_standard`` path.
"""

from __future__ import annotations

import re

import pytest
from hypothesis import HealthCheck, given, settings

from sonolus.backend._opt import ir  # ruff: ignore[import-private-name]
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
    optimize_and_finalize,
    run_passes,
)
from sonolus.backend.optimize.flow import BasicBlock, cfg_to_text
from sonolus.backend.place import BlockPlace, TempBlock
from tests.backend._cfg_gen import OBS_BLOCKS, OBS_CAPTURE_LEN, build_cfg, programs
from tests.backend._corpus import MODE_SETUP, iter_callbacks
from tests.backend._float32 import Float32Interpreter
from tests.backend.test_random_cfg import _ROM, _observe

SEL = PlayBlock.RuntimeUpdate  # read-only selector source (callback=None)

_SSA_PRE = ["cfg_cleanup", "ssa", "gvn", "dce"]
_SSA_RSW = ["cfg_cleanup", "ssa", "gvn", "dce", "rewrite_switch"]
_STD = ["cfg_cleanup", "ssa", "midend_standard", "lower", "packing"]


def _sc(name: str) -> BlockPlace:
    return BlockPlace(TempBlock(name, 1), 0, 0)


def _rd(name: str) -> IRGet:
    return IRGet(_sc(name))


def _sel(i: int = 0) -> IRGet:
    return IRGet(BlockPlace(SEL, i))


def _log(v) -> IRInstr:
    return IRInstr(Op.DebugLog, [v if not isinstance(v, (int, float)) else IRConst(v)])


def _text(build, phases, mode=Mode.PLAY, cb=None) -> str:
    return cfg_to_text(ir.debug_run(build(), mode, cb, phases=phases))


def _parse_sections(text: str) -> dict[int, str]:
    sections: dict[int, str] = {}
    cur = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^(\d+):$", line)
        if m:
            if cur is not None:
                sections[cur] = "\n".join(buf)
            cur = int(m.group(1))
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        sections[cur] = "\n".join(buf)
    return sections


def _switch_case_lines(section: str) -> list[str]:
    return [ln.strip() for ln in section.splitlines() if "->" in ln]


def _run_node(node, seed):
    it = Interpreter()
    it.blocks[3000] = list(_ROM)
    for blk, vals in (seed or {}).items():
        it.blocks[blk] = list(vals)
    it.run(node)
    return it


def _assert_semantics(build, mode=Mode.PLAY, cb=None, seed=None):
    ref = _run_node(
        cfg_to_engine_node(run_passes(build(), MINIMAL_PASSES, OptimizerConfig(mode=mode, callback=cb))), seed
    )
    std = _run_node(cfg_to_engine_node(ir.debug_run(build(), mode, cb, phases=_STD)), seed)
    assert ref.log == std.log, f"log mismatch: {ref.log} vs {std.log}"
    blocks = sorted((set(ref.blocks) | set(std.blocks)) - {10000, 3000})
    for blk in blocks:
        for i in range(32):
            a, b = ref.get(blk, i), std.get(blk, i)
            assert a == b, f"memory mismatch {blk}[{i}]: {a} vs {b}"
    return ref, std


def _find_node(root, func):
    seen = set()
    stack = [root]
    while stack:
        n = stack.pop()
        if not isinstance(n, FunctionNode) or id(n) in seen:
            continue
        seen.add(id(n))
        if n.func is func:
            return n
        stack.extend(n.args)
    return None


# ==========================================================================
# ifs_to_switch + combine_blocks structure.
# ==========================================================================


def _eq_chain(consts, tails=None, mid_stmt=None, mid_effect=None):
    """Build ``if x==c0 -> A0 elif x==c1 -> A1 ... else D``; each arm logs 100+i (or ``tails``).

    ``mid_stmt`` (index) inserts a statement into that chain block, making it
    non-empty so splicing stops there. ``mid_effect`` (index) instead stores the
    side-effecting call into a temp that is never read, so SSA promotion dissolves
    the store and leaves a bare FLAG_SIDE_EFFECT value with no FLAG_STMT_ROOT.
    """
    x = _sel(0)
    end = BasicBlock()
    heads = []
    arms = []
    for i, c in enumerate(consts):
        h = BasicBlock(test=IRPureInstr(Op.Equal, [x, IRConst(c)]))
        if mid_stmt == i:
            h.statements = [_log(-i - 1)]
        if mid_effect == i:
            h.statements = [IRSet(_sc(f"unread{i}"), _log(-i - 1))]
        a = BasicBlock(statements=[_log(100 + i)])
        a.connect_to(end, None)
        heads.append(h)
        arms.append(a)
    dflt = BasicBlock(statements=[_log(199)])
    dflt.connect_to(end, None)
    for i, h in enumerate(heads):
        h.connect_to(arms[i], None)  # true -> arm
        h.connect_to(heads[i + 1] if i + 1 < len(heads) else dflt, 0)  # false -> next / default
    return heads[0]


def test_equal_chain_of_three_becomes_one_multiway():
    build = lambda: _eq_chain([1, 2, 3])  # ruff: ignore[lambda-assignment]
    before = _text(build, _SSA_PRE)
    assert before.count("goto when") == 0  # all two-way ifs before
    after = _text(build, _SSA_RSW)
    secs = _parse_sections(after)
    switches = [s for s in secs.values() if "goto when" in s]
    assert len(switches) == 1, "the whole chain collapses into ONE multiway block"
    cases = _switch_case_lines(switches[0])
    assert sorted(c.split(" -> ")[0] for c in cases) == ["1", "2", "3", "default"]
    _assert_semantics(build, seed={SEL.value: [2.0]})
    _assert_semantics(build, seed={SEL.value: [7.0]})  # default arm


def test_single_equal_two_way_rewrites_edge_conds():
    # Just ifs_to_switch on one block: Equal(x, 5) -> test x, true edge cond 5,
    # false edge becomes default (still a two-way, printed as an if by cfg_to_text
    # since it is {5, default}). Semantics preserved.
    build = lambda: _eq_chain([5])  # ruff: ignore[lambda-assignment]
    after = _text(build, _SSA_RSW)
    # the Equal is gone from the terminator (test is the bare selector value now).
    head = _parse_sections(after)[0]
    assert "== 5" not in head.split("goto")[-1]
    _assert_semantics(build, seed={SEL.value: [5.0]})
    _assert_semantics(build, seed={SEL.value: [9.0]})


def test_non_empty_chain_block_stops_splicing():
    # The middle chain block carries a statement -> not empty -> splicing halts:
    # the head becomes a partial switch whose default still leads to a two-way.
    build = lambda: _eq_chain([1, 2, 3], mid_stmt=1)  # ruff: ignore[lambda-assignment]
    after = _text(build, _SSA_RSW)
    secs = _parse_sections(after)
    switches = [s for s in secs.values() if "goto when" in s]
    # first block splices only c==1 (block 2 is non-empty), so at least one switch
    # remains a proper multiway but not the full 3-case one.
    assert switches, "the first Equal still becomes a (partial) switch"
    assert all(len(_switch_case_lines(s)) < 4 for s in switches), "splicing stopped at the non-empty block"
    _assert_semantics(build, seed={SEL.value: [1.0]})
    _assert_semantics(build, seed={SEL.value: [2.0]})
    _assert_semantics(build, seed={SEL.value: [3.0]})
    _assert_semantics(build, seed={SEL.value: [8.0]})


def test_side_effecting_chain_block_not_spliced():
    # The block is still not empty: splicing it away would delete the effect.
    build = lambda: _eq_chain([1, 2, 3], mid_effect=1)  # ruff: ignore[lambda-assignment]
    for c in (1.0, 2.0, 3.0, 8.0):
        _assert_semantics(build, seed={SEL.value: [c]})
    after = _text(build, _SSA_RSW)
    assert "DebugLog(-2)" in after, "the side effect must survive rewrite_switch"


def test_duplicate_cond_edge_dropped():
    # x==1 -> A elif x==1 -> B else C: the second (duplicate) case is unreachable
    # and dropped; only one case-1 edge survives.
    build = lambda: _eq_chain([1, 1])  # ruff: ignore[lambda-assignment]
    after = _text(build, _SSA_RSW)
    # exactly one edge with cond 1 across the head block.
    head = _parse_sections(after)[0]
    ones = [c for c in _switch_case_lines(head) if c.startswith("1 ->")]
    assert len(ones) <= 1
    # B (log 101) is unreachable -> gone.
    assert "DebugLog(101)" not in after
    _assert_semantics(build, seed={SEL.value: [1.0]})
    _assert_semantics(build, seed={SEL.value: [5.0]})


def _check_dispatch(entry, selector, expected, expected_f32):
    for level in (MINIMAL_PASSES, FAST_PASSES, STANDARD_PASSES):
        node = optimize_and_finalize(entry, level, OptimizerConfig(Mode.PLAY))
        for interpreter, log in ((Interpreter(), expected), (Float32Interpreter(), expected_f32)):
            interpreter.blocks[SEL] = [selector, 0]
            interpreter.run(node)
            assert interpreter.log == log


@pytest.mark.parametrize(("low", "high"), [(2**24, 2**24 + 1), (1, 1 + 2**-25), (0, 2**-150)])
def test_merged_switch_preserves_first_match_after_rounding(low, high):
    # Sorting would put low first. In float32 both labels match the selector.
    _check_dispatch(_eq_chain([high, low]), low, [101], [100])


def test_case_hitting_the_default_can_hide_a_later_float32_match():
    entry = BasicBlock(test=_sel())
    default = BasicBlock(statements=[_log(1)])
    entry.connect_to(default, 2**24)
    entry.connect_to(BasicBlock(statements=[_log(2)]), 2**24 + 1)
    entry.connect_to(default)
    _check_dispatch(entry, 2**24, [1], [1])


@pytest.mark.parametrize(
    ("test", "label"),
    [
        (IRConst(2**24), 2**24 + 1),
        (IRPureInstr(Op.Equal, [IRConst(2**24), IRConst(2**24 + 1)]), 1),
        (IRPureInstr(Op.Not, [IRConst(2**-150)]), 1),
        (IRPureInstr(Op.Sign, [IRConst(-(2**-150))]), 0),
        (IRPureInstr(Op.And, [IRConst(1), IRConst(2**-150), IRConst(1)]), 0),
        (IRPureInstr(Op.Or, [IRConst(0), IRConst(2**-150), IRConst(5)]), 5),
    ],
)
def test_constant_test_can_match_only_in_float32(test, label):
    entry = BasicBlock(test=test)
    entry.connect_to(BasicBlock(statements=[_log(1)]), label)
    entry.connect_to(BasicBlock(statements=[_log(0)]))
    _check_dispatch(entry, 0, [0], [1])


@pytest.mark.parametrize("with_default", [False, True])
def test_switch_pruning_keeps_a_float32_match_from_a_phi(with_default):
    entry = BasicBlock(test=_sel())
    left = BasicBlock(statements=[IRSet(_sc("x"), IRConst(2**24))])
    right = BasicBlock(statements=[IRSet(_sc("x"), IRConst(4))])
    join = BasicBlock(statements=[_log(1), _log(2)], test=_rd("x"))
    entry.connect_to(left, 0)
    entry.connect_to(right)
    left.connect_to(join)
    right.connect_to(join)
    join.connect_to(BasicBlock(statements=[_log(3)]), 2**24 + 1)
    join.connect_to(BasicBlock(statements=[_log(4)]), 4)
    if with_default:
        join.connect_to(BasicBlock(statements=[_log(5)]))

    _check_dispatch(entry, 0, [1, 2, 5] if with_default else [1, 2], [1, 2, 3])
    _check_dispatch(entry, 1, [1, 2, 4], [1, 2, 4])


def test_dropping_a_duplicate_case_can_enable_a_later_splice():
    def build():
        first, second, third, fourth = [
            BasicBlock(test=IRPureInstr(Op.Equal, [_sel(), IRConst(c)])) for c in (1, 1, 3, 4)
        ]
        first.connect_to(BasicBlock(statements=[_log(1)]), None)
        first.connect_to(second, 0)
        # Once the second test for 1 is gone, only the third block reaches the fourth.
        second.connect_to(fourth, None)
        second.connect_to(third, 0)
        third.connect_to(BasicBlock(statements=[_log(3)]), None)
        third.connect_to(fourth, 0)
        fourth.connect_to(BasicBlock(statements=[_log(4)]), None)
        fourth.connect_to(BasicBlock(statements=[_log(-1)]), 0)
        return first

    after = _text(build, _SSA_RSW)
    assert after.count("goto when") == 1
    assert len(_switch_case_lines(_parse_sections(after)[0])) == 4
    for value in (1, 2, 3, 4):
        _assert_semantics(build, seed={SEL.value: [value]})


def test_late_phi_conflict_preserves_the_successful_prefix():
    def build():
        first, second, third = [BasicBlock(test=IRPureInstr(Op.Equal, [_sel(), IRConst(c)])) for c in (1, 2, 3)]
        first.statements = [IRSet(_sc("r"), IRConst(7)), IRSet(_sc("z"), IRConst(12))]
        first.connect_to(BasicBlock(statements=[_log(10)]), None)
        first.connect_to(second, 0)
        shared = BasicBlock(statements=[_log(_rd("r")), _log(99)])
        second.connect_to(shared, None)
        second.connect_to(third, 0)
        # The third case is safe on its own, but its default conflicts with the newly added second case.
        third.statements = [IRSet(_sc("r"), _rd("z"))]
        third.connect_to(BasicBlock(statements=[_log(30)]), None)
        third.connect_to(shared, 0)
        return first

    after = _text(build, _SSA_RSW)
    assert after.count("goto when") == 2
    assert len(_switch_case_lines(_parse_sections(after)[0])) == 3
    for value, expected in ((2, [7, 99]), (3, [30]), (4, [12, 99])):
        _, standard = _assert_semantics(build, seed={SEL.value: [value]})
        assert standard.log == expected


def test_phis_at_targets_preserved():
    # Each arm assigns a distinct value to r; the join reads r via a phi. After
    # rewrite_switch the per-edge phi operands must still line up (verify() runs
    # after the phase, and interpretation confirms the value).
    def build():
        x = _sel(0)
        h1 = BasicBlock(test=IRPureInstr(Op.Equal, [x, IRConst(1)]))
        h2 = BasicBlock(test=IRPureInstr(Op.Equal, [x, IRConst(2)]))
        a1 = BasicBlock(statements=[IRSet(_sc("r"), IRConst(11))])
        a2 = BasicBlock(statements=[IRSet(_sc("r"), IRConst(22))])
        d = BasicBlock(statements=[IRSet(_sc("r"), IRConst(99))])
        # two statements so cfg_cleanup does not tail-duplicate the join into the
        # arms (which would eliminate the phi we are checking survives).
        join = BasicBlock(statements=[_log(_rd("r")), IRInstr(Op.DebugPause, [_rd("r")])])
        h1.connect_to(a1, None)
        h1.connect_to(h2, 0)
        h2.connect_to(a2, None)
        h2.connect_to(d, 0)
        for arm in (a1, a2, d):
            arm.connect_to(join, None)
        return h1

    after = _text(build, _SSA_RSW)
    assert "goto when" in after
    assert "phi(" in after  # the join phi survives
    std = None
    for c in (1.0, 2.0, 3.0):
        _, std = _assert_semantics(build, seed={SEL.value: [c]})
    assert std.log == [99.0]  # last run: default arm


def test_combine_blocks_refuses_splice_with_escaping_const_phi():
    # combine_blocks would splice the same-test empty default block ``nxt`` up into
    # the head, but ``nxt`` shares successor A with the head and A's phi carries a
    # DISTINCT operand on the nxt->A edge (r == 5, defined in nxt) vs the head->A
    # edge (r == 7). Splicing would give the head two parallel edges to A with
    # unequal phi operands, so both switch blocks must survive.
    def build():
        x = _sel(0)
        b = BasicBlock(statements=[IRSet(_sc("r"), IRConst(7))], test=IRPureInstr(Op.Equal, [x, IRConst(1)]))
        nxt = BasicBlock(statements=[IRSet(_sc("r"), IRConst(5))], test=IRPureInstr(Op.Equal, [x, IRConst(2)]))
        a = BasicBlock(statements=[_log(_rd("r")), IRInstr(Op.DebugPause, [_rd("r")])])
        d = BasicBlock(statements=[_log(199)])
        end = BasicBlock()
        b.connect_to(a, None)  # x == 1 -> A
        b.connect_to(nxt, 0)  # else -> nxt (default)
        nxt.connect_to(a, None)  # x == 2 -> A (shared successor)
        nxt.connect_to(d, 0)  # else -> D
        a.connect_to(end, None)
        d.connect_to(end, None)
        return b

    after = _text(build, _SSA_RSW)  # verify() runs inside debug_run after the phase
    assert after.count("goto when") == 2, "the escaping-const default block must NOT be spliced"
    assert "phi(" in after  # the shared-successor phi with distinct per-edge operands survives
    _assert_semantics(build, seed={SEL.value: [1.0]})
    _assert_semantics(build, seed={SEL.value: [2.0]})
    _assert_semantics(build, seed={SEL.value: [3.0]})


def test_combine_blocks_refuses_splice_with_unequal_head_defined_phi_operands():
    # Both operands of the shared-successor phi are defined in the head. The
    # default block only copies z into r, but splicing it would still give the
    # head parallel edges to A with unequal operands (7 and 12).
    def build():
        x = _sel(0)
        b = BasicBlock(
            statements=[IRSet(_sc("r"), IRConst(7)), IRSet(_sc("z"), IRConst(12))],
            test=IRPureInstr(Op.Equal, [x, IRConst(1)]),
        )
        nxt = BasicBlock(statements=[IRSet(_sc("r"), _rd("z"))], test=IRPureInstr(Op.Equal, [x, IRConst(2)]))
        a = BasicBlock(statements=[_log(_rd("r")), IRInstr(Op.DebugPause, [_rd("r")])])
        d = BasicBlock(statements=[_log(199)])
        end = BasicBlock()
        b.connect_to(a, None)
        b.connect_to(nxt, 0)
        nxt.connect_to(a, None)
        nxt.connect_to(d, 0)
        a.connect_to(end, None)
        d.connect_to(end, None)
        return b

    after = _text(build, _SSA_RSW)
    assert after.count("goto when") == 2, "the unequal-operand default block must NOT be spliced"
    assert "phi(" in after
    _assert_semantics(build, seed={SEL.value: [1.0]})
    _assert_semantics(build, seed={SEL.value: [2.0]})
    _assert_semantics(build, seed={SEL.value: [3.0]})


def test_normalize_switch_downstream_emits_switch_integer_with_default():
    # An arithmetic-progression Equal chain (x==10, 20, 30) collapses to a multiway
    # with cases {10, 20, 30}; downstream normalize_switch (in lower_from_ssa)
    # rewrites those to 0..2 with test (x-10)/10, so emission produces a
    # SwitchIntegerWithDefault node (the runtime's fast dispatch form).
    build = lambda: _eq_chain([10, 20, 30])  # ruff: ignore[lambda-assignment]
    cfg = ir.debug_run(build(), Mode.PLAY, None, phases=_STD)
    node = cfg_to_engine_node(cfg)
    assert _find_node(node, Op.SwitchIntegerWithDefault) is not None, "expected contiguous integer switch"
    assert _find_node(node, Op.SwitchWithDefault) is None
    for c in (10.0, 20.0, 30.0, 5.0):
        _assert_semantics(build, seed={SEL.value: [c]})


# Case sets whose ``(test - off) / stride`` rewrite misdispatches under the runtime's
# f32: some test matching no case rounds exactly onto a case index and takes its arm.
# Ground truth is an f32 model of the emitted expression, not the optimizer, and each
# entry has a brute-force-confirmed misdispatch.
_F32_UNSAFE_CASE_SETS = [
    (-1, 0, 1),  # off -1: a band of near-zero tests rounds to index 1
    (0, 4, 8),  # stride 4: the smallest positive f32 divides down to index 0
    (-3, -2, -1),  # off -3: the upper neighbor of -1 rounds to index 2
    (-8, -6, -4, -2),  # off -8, stride 2: the upper neighbor of -4 rounds to index 2
]

# The same rewrite on sets the f32 arithmetic keeps exact, so the guard must not
# decline them: over-declining costs the whole jump-table dispatch.
_F32_SAFE_CASE_SETS = [
    tuple(range(1, 9)),
    (5, 10, 15, 20),
    (100, 200, 300, 400),
    (1000, 2000, 4000),  # gapped: reaches the table through the dense fallback
    (3, 6, 12),  # gapped
]


@pytest.mark.parametrize("cases", _F32_UNSAFE_CASE_SETS, ids=str)
def test_normalize_switch_declines_f32_unsafe_case_sets(cases):
    # The equality-chain fallback compares the raw test against each case, so no
    # rounding can move a dispatch: it is the always-safe form to land on.
    node = cfg_to_engine_node(ir.debug_run(_eq_chain(list(cases)), Mode.PLAY, None, phases=_STD))
    assert _find_node(node, Op.SwitchIntegerWithDefault) is None, "the arithmetic rewrite must be declined"
    assert _find_node(node, Op.SwitchWithDefault) is not None, "expected the equality-chain fallback"


@pytest.mark.parametrize("cases", _F32_SAFE_CASE_SETS, ids=str)
def test_normalize_switch_still_normalizes_f32_safe_case_sets(cases):
    node = cfg_to_engine_node(ir.debug_run(_eq_chain(list(cases)), Mode.PLAY, None, phases=_STD))
    assert _find_node(node, Op.SwitchIntegerWithDefault) is not None, "expected contiguous integer switch"
    assert _find_node(node, Op.SwitchWithDefault) is None


def test_declined_switch_dispatches_like_minimal_at_a_case_neighbor():
    # {-1, 0, 1} is the one unsafe set whose misdispatch the f64 interpreter can see: it
    # subtracts an offset of -1, and the smallest positive f32 vanishes against 1.0 in
    # both widths, so an unguarded standard build takes the ``x == 0`` arm where MINIMAL
    # takes the default. The other three round away only in f32, where the oracle agrees
    # with the optimizer, so the node-shape test above is all that pins them.
    build = lambda: _eq_chain([-1, 0, 1])  # ruff: ignore[lambda-assignment]
    _assert_semantics(build, seed={SEL.value: [2.0**-149]})  # the smallest positive f32
    for c in (-1.0, 0.0, 1.0, 7.0):
        _assert_semantics(build, seed={SEL.value: [c]})


def test_rewrite_switch_noop_when_no_equal_chain():
    # A plain two-way (test is not Equal-of-const) is untouched.
    def build():
        b = BasicBlock(test=_sel(0))
        t = BasicBlock(statements=[_log(1)])
        f = BasicBlock(statements=[_log(0)])
        b.connect_to(f, 0)
        b.connect_to(t, None)
        t.connect_to(BasicBlock(), None)
        f.connect_to(BasicBlock(), None)
        return b

    assert _text(build, _SSA_PRE) == _text(build, _SSA_RSW)


# ==========================================================================
# Corpus: the whole pydori callback set through the standard-with-LICM+
# rewrite_switch mid-end, then lower_from_ssa + allocate + emit.
# ==========================================================================


def _effective_count(node, mode, cb) -> int:
    from tools.metrics import analyze_node

    return analyze_node(node, mode, cb)["effective_node_count"]


@pytest.mark.parametrize("mode", list(MODE_SETUP))
def test_corpus_standard_midend_pipeline(mode):
    total = changed = 0
    eff_fast_sum = eff_std_sum = 0
    regressions = []
    for label, cb, factory in iter_callbacks(mode):
        # fast baseline vs standard (+ LICM + rewrite_switch). verify()
        # runs after every phase inside debug_run, so a green run == valid SSA/CFG
        # at each stage for both paths.
        fast_cfg = ir.debug_run(factory(), mode, cb, phases=["cfg_cleanup", "ssa", "midend", "lower", "packing"])
        std_cfg = ir.debug_run(factory(), mode, cb, phases=_STD)
        node_fast = cfg_to_engine_node(fast_cfg)
        node_std = cfg_to_engine_node(std_cfg)  # emit must succeed
        total += 1
        if cfg_to_text(fast_cfg) != cfg_to_text(std_cfg):
            changed += 1
        ef = _effective_count(node_fast, mode, cb)
        es = _effective_count(node_std, mode, cb)
        eff_fast_sum += ef
        eff_std_sum += es
        if es > ef:
            regressions.append((label, ef, es))
    assert total > 0
    print(
        f"\n[rewrite_switch+LICM corpus/{mode.name}] callbacks={total} changed={changed} "
        f"eff_fast={eff_fast_sum} eff_std={eff_std_sum} delta={eff_std_sum - eff_fast_sum} "
        f"regressed={len(regressions)}"
    )
    # rewrite_switch removes branch blocks (fewer nodes); LICM materialises a few
    # invariant temps. On the switch/loop-heavy corpus the net effective count must
    # not regress overall.
    assert eff_std_sum <= eff_fast_sum, f"{mode.name}: effective node count regressed: {regressions[:5]}"


# ==========================================================================
# Random-CFG differential: standard-with-LICM+rewrite_switch vs MINIMAL.
# ==========================================================================


def _std_observe(build, config, blocks=OBS_BLOCKS, length=OBS_CAPTURE_LEN):
    cfg = ir.debug_run(build(), config.mode, config.callback, phases=_STD)
    node = cfg_to_engine_node(cfg)
    it = Interpreter()
    it.blocks[3000] = list(_ROM)
    ret = it.run(node)
    return _observe(it, ret, blocks, length)


def _min_observe(build, config, blocks=OBS_BLOCKS, length=OBS_CAPTURE_LEN):
    node = cfg_to_engine_node(run_passes(build(), MINIMAL_PASSES, config))
    it = Interpreter()
    it.blocks[3000] = list(_ROM)
    ret = it.run(node)
    return _observe(it, ret, blocks, length)


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(program=programs())
def test_random_cfg_standard_matches_minimal(program):
    build = lambda: build_cfg(program)  # ruff: ignore[lambda-assignment]
    config = OptimizerConfig()
    ref = _min_observe(build, config)
    got = _std_observe(build, config)
    assert got == ref, "standard-with-LICM+rewrite_switch diverged from the MINIMAL reference"


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(program=programs(max_depth=4))
def test_random_cfg_standard_matches_minimal_deep(program):
    build = lambda: build_cfg(program)  # ruff: ignore[lambda-assignment]
    config = OptimizerConfig()
    assert _std_observe(build, config) == _min_observe(build, config)
