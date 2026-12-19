"""Marshal round-trips over hand-built CFGs covering every CFG shape.

Faithfulness is checked modulo the exporter's deterministic temp renumbering
(``canon_text``); ``assert_idempotent`` additionally pins byte-for-byte
export/import stability.
"""

from __future__ import annotations

import math
import struct

import pytest

from sonolus.backend._opt import ir  # ruff: ignore[import-private-name]
from sonolus.backend.blocks import BlockData, PlayBlock, PreviewBlock
from sonolus.backend.ir import IRConst, IRGet, IRInstr, IRPureInstr, IRSet
from sonolus.backend.mode import Mode
from sonolus.backend.ops import Op
from sonolus.backend.optimize.flow import BasicBlock, cfg_to_text
from sonolus.backend.place import BlockPlace, SSAPlace, TempBlock
from tests.backend._roundtrip_helpers import assert_faithful, assert_idempotent, roundtrip


def _scalar(name):
    return BlockPlace(TempBlock(name, 1), 0, 0)


def test_empty_exit_block():
    b0 = BasicBlock()
    assert_faithful(b0)
    assert cfg_to_text(roundtrip(b0)).strip() == "0:\n  goto exit".strip()


def test_unconditional_edge():
    b0 = BasicBlock()
    b1 = BasicBlock()
    b0.connect_to(b1, None)
    rt = assert_faithful(b0)
    assert "goto 1" in cfg_to_text(rt)


def test_two_way_branch():
    b0 = BasicBlock()
    t = BasicBlock()
    f = BasicBlock()
    b0.statements = [IRSet(_scalar("v1"), IRPureInstr(Op.Less, [IRGet(_scalar("v0")), IRConst(3)]))]
    b0.test = IRGet(_scalar("v1"))
    b0.connect_to(f, 0)
    b0.connect_to(t, None)
    text = cfg_to_text(assert_faithful(b0))
    assert "if " in text
    assert " else " in text


def test_multiway_with_default():
    b0 = BasicBlock()
    targets = [BasicBlock() for _ in range(4)]
    b0.test = IRGet(_scalar("v0"))
    for c, blk in zip([0, 1, 2], targets[:3], strict=True):
        b0.connect_to(blk, c)
    b0.connect_to(targets[3], None)
    text = cfg_to_text(assert_faithful(b0))
    assert "goto when" in text
    assert "default ->" in text


def test_multiway_without_default():
    # Generator-style default-less multi-way block (missing default == exit).
    b0 = BasicBlock()
    targets = [BasicBlock() for _ in range(3)]
    b0.test = IRGet(_scalar("v0"))
    for c, blk in zip([0, 1, 2], targets, strict=True):
        b0.connect_to(blk, c)
    text = cfg_to_text(assert_faithful(b0))
    assert "goto when" in text
    assert "default ->" not in text


def test_parallel_edges():
    # Two edges between the same block pair with different conds.
    b0 = BasicBlock()
    dst = BasicBlock()
    other = BasicBlock()
    b0.test = IRGet(_scalar("v0"))
    b0.connect_to(dst, 0)
    b0.connect_to(dst, None)  # parallel: same src->dst pair, different cond
    b0.connect_to(other, 1)
    assert_faithful(b0)
    assert_idempotent(b0)


@pytest.mark.parametrize("cond", [None, 0])
def test_duplicate_edge_labels_are_rejected(cond):
    entry = BasicBlock()
    entry.connect_to(BasicBlock(), cond)

    with pytest.raises(ValueError, match=f"duplicate outgoing edge label: {cond!r}"):
        entry.connect_to(BasicBlock(), cond)


def test_bare_side_effecting_statement():
    b0 = BasicBlock()
    b0.statements = [IRInstr(Op.Break, [IRConst(1), IRGet(_scalar("v0"))])]
    rt = assert_faithful(b0)
    assert "Break(1, " in cfg_to_text(rt)


def test_irset_of_effectful_instr_random():
    b0 = BasicBlock()
    b0.statements = [IRSet(_scalar("v1"), IRInstr(Op.Random, [IRConst(0), IRConst(1)]))]
    rt = assert_faithful(b0)
    assert "Random(0, 1)" in cfg_to_text(rt)


def test_pointer_deref_block_is_blockplace():
    b0 = BasicBlock()
    # block is itself a place (pointer): deref p at a dynamic index.
    ptr = _scalar("p")
    idx = _scalar("i")
    place = BlockPlace(block=ptr, index=idx, offset=0)
    b0.statements = [IRSet(place, IRConst(5))]
    assert_faithful(b0)
    assert_idempotent(b0)
    assert "[i]" in cfg_to_text(b0)  # sanity of the source shape


@pytest.mark.parametrize("folded_first", [False, True])
def test_scalar_base_addresses_share_a_place_without_aliasing_other_sizes(folded_first):
    addresses = [
        _scalar("x"),
        BlockPlace(TempBlock("x"), IRConst(0)),
        BlockPlace(TempBlock("x"), 3, -3),
    ]
    if folded_first:
        addresses.reverse()
    addresses.extend([TempBlock("x", 2)[0], TempBlock("x", 0)[0]])
    cfg = BasicBlock(statements=[IRSet(place, IRConst(1)) for place in addresses])
    func = ir.marshal_in(cfg, None, None)
    assert func.verify()
    assert func.stats()["temps"] == 3
    assert func.stats()["places"] == 3
    exported = ir.to_basic_blocks(func)
    assert [stmt.place.block.size for stmt in exported.statements] == [1, 1, 1, 2, 0]


def test_interned_scalar_still_rejects_a_boolean_index():
    cfg = BasicBlock(statements=[IRSet(_scalar("x"), IRConst(1)), IRSet(TempBlock("x")[False], IRConst(2))])
    with pytest.raises(ValueError, match="Unsupported index: False"):
        ir.marshal_in(cfg, None, None)


def test_array_temps():
    b0 = BasicBlock()
    arr = TempBlock("a3", 8)
    b0.statements = [
        IRSet(BlockPlace(arr, 2, 0), IRConst(1)),  # constant index -> offset folds
        IRSet(BlockPlace(arr, IRGet(_scalar("v0")), 0), IRConst(2)),  # dynamic index
        IRSet(_scalar("out"), IRGet(BlockPlace(arr, IRGet(_scalar("v0")), 1))),  # dynamic + offset
    ]
    rt = assert_faithful(b0)
    text = cfg_to_text(rt)
    assert "[2]" in text  # folded constant index
    assert " + 1]" in text  # dynamic index with offset


def test_size0_temp():
    b0 = BasicBlock()
    e = TempBlock("e", 0)
    b0.statements = [IRSet(BlockPlace(e, 0, 0), IRConst(0))]
    rt = assert_faithful(b0)
    assert "[0]" in cfg_to_text(rt)


@pytest.mark.parametrize("op", [Op.Add, Op.Subtract, Op.Multiply, Op.Divide, Op.Power, Op.Mod, Op.Rem])
def test_variadic_arithmetic_keeps_its_operands_in_order(op):
    expression = IRPureInstr(op, [IRGet(_scalar("x")), IRConst(2), IRConst(3), IRConst(4)])
    cfg = BasicBlock(statements=[IRSet(_scalar("result"), expression)])
    imported = assert_faithful(cfg)
    assert len(imported.statements[0].value.args) == 4
    assert_idempotent(cfg)


def test_wide_division_with_variable_operands_stays_flat():
    expression = IRPureInstr(Op.Divide, [IRGet(_scalar("x"))] * 5000)
    cfg = BasicBlock(statements=[IRSet(_scalar("result"), expression)])
    imported = roundtrip(cfg)
    assert len(imported.statements[0].value.args) == 5000


def test_zero_and_wide_operand_lists_round_trip_in_order():
    args = [IRConst(i + 0.5) for i in range(65)]
    b0 = BasicBlock(
        statements=[IRInstr(Op.DebugPause, []), IRSet(_scalar("wide"), IRPureInstr(Op.SwitchInteger, args))]
    )

    rt = assert_faithful(b0)
    assert_idempotent(b0)
    assert rt.statements[0].args == []
    assert [arg.value for arg in rt.statements[1].value.args] == [i + 0.5 for i in range(65)]


def test_operand_count_beyond_arena_limit_is_rejected():
    b0 = BasicBlock(statements=[IRSet(_scalar("too_wide"), IRPureInstr(Op.SwitchInteger, [IRConst(0)] * 32768))])

    with pytest.raises(ValueError, match=r"operand count 32768 exceeds the int16 limit"):
        ir.marshal_in(b0, None, None)


def test_exact_arena_operand_limit_is_accepted():
    b0 = BasicBlock(statements=[IRSet(_scalar("max_width"), IRPureInstr(Op.SwitchInteger, [IRConst(0)] * 32767))])

    func = ir.marshal_in(b0, None, None)
    assert func.verify()
    assert func.stats()["args"] == 32768  # 32767 for SwitchInteger, then one for the enclosing set


def test_operand_count_beyond_int32_is_rejected_before_narrowing():
    # A real list subtype is intentional: IRPureInstr's public annotation accepts
    # list[IRExpr], and this reproduces narrowing without allocating 16+ GiB.
    class HugeArgs(list):  # noqa: FURB189
        def __len__(self):
            return 1 << 31

    b0 = BasicBlock(statements=[IRSet(_scalar("impossible_width"), IRPureInstr(Op.SwitchInteger, HugeArgs()))])

    with pytest.raises(ValueError, match=r"operand count 2147483648 exceeds the int16 limit"):
        ir.marshal_in(b0, None, None)


def test_raw_int_block_without_mode():
    b0 = BasicBlock()
    # Post-optimization temp memory place (raw int 10000) and result markers.
    b0.statements = [
        IRSet(BlockPlace(10000, 0, 5), IRConst(1)),
        IRSet(BlockPlace(-1, 0, 0), IRConst(1)),
    ]
    rt = assert_faithful(b0, mode=None, callback=None)
    text = cfg_to_text(rt)
    assert "10000[5]" in text
    assert "-1[0]" in text


def test_raw_int_block_with_mode_resolves_writability_but_keeps_display():
    b0 = BasicBlock()
    b0.statements = [IRSet(BlockPlace(10000, 0, 3), IRConst(1))]
    # With a mode, 10000 resolves to TemporaryMemory (writable) for semantics,
    # but the display stays a raw int so text round-trips exactly.
    rt = roundtrip(b0, mode=Mode.PLAY, callback="updateSequential")
    assert "10000[3]" in cfg_to_text(rt)


def test_blockdata_enum_block():
    b0 = BasicBlock()
    b0.statements = [IRSet(_scalar("v0"), IRGet(BlockPlace(PlayBlock.EntityData, 4, 0)))]
    rt = roundtrip(b0, mode=Mode.PLAY, callback="updateSequential")
    assert "EntityData[4]" in cfg_to_text(rt)


def test_block_test_expression():
    b0 = BasicBlock()
    t = BasicBlock()
    f = BasicBlock()
    b0.test = IRPureInstr(Op.Equal, [IRGet(_scalar("v0")), IRConst(6.5)])
    b0.connect_to(f, 0)
    b0.connect_to(t, None)
    rt = assert_faithful(b0)
    assert "== 6.5" in cfg_to_text(rt)


def _first_value_bits(cfg):
    stmt = cfg.statements[0]
    return struct.pack("<d", float(stmt.value.value))


def test_nan_inf_consts_bitlevel_roundtrip():
    for value in (float("nan"), float("inf"), float("-inf")):
        b0 = BasicBlock()
        b0.statements = [IRSet(_scalar("v0"), IRConst(value))]
        rt = roundtrip(b0)
        got = float(rt.statements[0].value.value)
        if math.isnan(value):
            assert math.isnan(got)
            assert struct.pack("<d", got) == struct.pack("<d", math.nan)
        else:
            assert struct.pack("<d", got) == struct.pack("<d", value)


def test_const_display_is_one_form_per_value():
    # An integral value has one display no matter which spelling built it: IRConst(3.0) round-trips as
    # 3, not 3.0. Only a non-integral value keeps a decimal point.
    b0 = BasicBlock()
    b0.statements = [
        IRSet(_scalar("i"), IRConst(7)),
        IRSet(_scalar("f"), IRConst(3.5)),
        IRSet(_scalar("g"), IRPureInstr(Op.Add, [IRConst(3.0), IRConst(4)])),
    ]
    text = cfg_to_text(roundtrip(b0))
    assert "<- 7\n" in text
    assert "3.5" in text
    assert "3 + 4" in text


def test_self_loop():
    b0 = BasicBlock()
    b1 = BasicBlock()
    b0.connect_to(b1, None)
    b1.statements = [IRSet(_scalar("v0"), IRPureInstr(Op.Add, [IRGet(_scalar("v0")), IRConst(1)]))]
    b1.test = IRGet(_scalar("v0"))
    b1.connect_to(b1, 0)  # self loop
    exit_b = BasicBlock()
    b1.connect_to(exit_b, None)
    assert_faithful(b0)
    assert_idempotent(b0)


# --------------------------------------------------------------------------
# Negative marshal-in validation: the marshal-in contract rejects malformed input
# with a clear error rather than miscompiling. Each of ir.pyx's input rejection
# paths is covered here.
# --------------------------------------------------------------------------


def test_marshal_in_rejects_prepopulated_phis():
    # Marshal-in input is non-SSA; a block carrying phis is rejected.
    b0 = BasicBlock()
    b0.phis = {TempBlock("x", 1): {}}
    with pytest.raises(ValueError, match=r"block\.phis must be empty"):
        ir.marshal_in(b0, None, None)


def test_marshal_in_rejects_ssa_place():
    b0 = BasicBlock()
    b0.statements = [IRSet(SSAPlace("x", 0), IRConst(1))]
    with pytest.raises(ValueError, match="SSA places are not valid marshal-in input"):
        ir.marshal_in(b0, None, None)


def test_marshal_in_rejects_unsupported_ir_value():
    b0 = BasicBlock()
    b0.statements = [IRSet(_scalar("x"), "not-an-ir-node")]
    with pytest.raises(ValueError, match="Unsupported IR value"):
        ir.marshal_in(b0, None, None)


def test_marshal_in_rejects_unsupported_block_value():
    b0 = BasicBlock()
    b0.statements = [IRSet(BlockPlace("bad-block", 0, 0), IRConst(1))]
    with pytest.raises(ValueError, match="Unsupported block value"):
        ir.marshal_in(b0, None, None)


def test_marshal_in_rejects_block_enum_from_another_mode():
    b0 = BasicBlock()
    b0.statements = [IRSet(_scalar("x"), IRGet(BlockPlace(PreviewBlock.RuntimeEnvironment, 0, 0)))]
    with pytest.raises(
        ValueError,
        match=r"Block PreviewBlock\.RuntimeEnvironment is not valid for PlayBlock",
    ):
        ir.marshal_in(b0, Mode.PLAY, None)


def test_marshal_in_rejects_plain_block_data_for_mode():
    b0 = BasicBlock()
    block = BlockData(1000, set(), set())
    b0.statements = [IRSet(_scalar("x"), IRGet(BlockPlace(block, 0, 0)))]
    with pytest.raises(ValueError, match=r"Block 1000 is not valid for PlayBlock"):
        ir.marshal_in(b0, Mode.PLAY, None)
