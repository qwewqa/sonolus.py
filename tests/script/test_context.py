"""Tests for frontend context state and lowering it into optimizer CFG blocks."""

import math

import pytest

from sonolus.backend.ir import IRConst
from sonolus.backend.mode import Mode
from sonolus.backend.optimize.flow import traverse_cfg_preorder
from sonolus.backend.place import BlockPlace, TempBlock
from sonolus.backend.rom import ROM_ZERO_COUNT, ROM_ZERO_START
from sonolus.build.compile import callback_to_context
from sonolus.script.internal.context import (
    CallbackContextState,
    Context,
    ModeContextState,
    ProjectContextState,
    ReadOnlyMemory,
    context_to_cfg,
    ctx,
    using_ctx,
)
from sonolus.script.internal.meta_fn import meta_fn
from sonolus.script.num import Num
from sonolus.script.runtime import time


def test_explicit_array_name_preserves_size_with_the_scalar_prefix():
    context = Context(ProjectContextState(), ModeContextState(Mode.PLAY), CallbackContextState("updateSequential"))
    assert context.alloc("v", size=2).block == TempBlock("v1", 2)
    assert context.alloc().block == TempBlock("v2", 1)


def test_unrolled_iterations_do_not_accumulate_expression_bindings():
    scopes = []

    @meta_fn
    def observe():
        scopes.append(set(ctx().scope._bindings))

    def callback():
        t = time()
        total = 0
        choices = (1, 2)
        for i in (1, 2, 3):
            observe()
            total += 1 if (t > i and i in choices) or -i <= t < 0 else 0
            observe()
        return total

    callback_to_context(ProjectContextState(), ModeContextState(Mode.PLAY), callback, "updateSequential")
    assert len(scopes) == 6
    assert all(scope == scopes[0] for scope in scopes)


def test_read_only_memory_reserves_contiguous_positive_zeros_after_special_values():
    rom = ReadOnlyMemory()

    assert math.isnan(rom.values[0])
    assert rom.values[1:ROM_ZERO_START] == [float("inf"), float("-inf")]
    assert len(rom.values) == ROM_ZERO_START + ROM_ZERO_COUNT
    assert rom.values[ROM_ZERO_START:] == [0.0] * ROM_ZERO_COUNT
    assert all(math.copysign(1.0, value) == 1.0 for value in rom.values[ROM_ZERO_START:])


def test_read_only_memory_allocates_interned_values_after_reserved_zeros():
    rom = ReadOnlyMemory()

    place = rom[12.5, 13.5]

    assert place.index == ROM_ZERO_START + ROM_ZERO_COUNT
    assert rom.values[-2:] == [12.5, 13.5]


@pytest.mark.parametrize("mode", list(Mode))
def test_rom_constants_accept_enum_and_integer_ids_but_not_dynamic_blocks(mode):
    context = Context(ProjectContextState(), ModeContextState(mode), CallbackContextState("preprocess"))
    with using_ctx(context):
        place = context.rom[12.5,]
        for block in (mode.blocks.EngineRom, int(mode.blocks.EngineRom)):
            value = Num._from_place_(BlockPlace(block, place.index))
            assert value._is_py_()
            assert value._as_py_() == 12.5
        for block in (TempBlock("temp"), BlockPlace(TempBlock("block_id"), 0), IRConst(int(mode.blocks.EngineRom))):
            assert not Num._from_place_(BlockPlace(block, place.index))._is_py_()
    with using_ctx(None):
        assert not Num._from_place_(place)._is_py_()


def test_context_to_cfg_visits_each_context_once_with_pending_cross_edges_and_cycles():
    project_state = ProjectContextState()
    mode_state = ModeContextState(Mode.PLAY)
    callback_state = CallbackContextState("update")
    contexts = [Context(project_state, mode_state, callback_state) for _ in range(6)]
    for identifier, context in enumerate(contexts):
        context.test = IRConst(identifier)
    root, a, b, c, d, e = contexts
    root.outgoing.update({0: a, 1: b, None: c})
    c.outgoing[None] = a
    b.outgoing[None] = d
    d.outgoing[None] = e
    a.outgoing[None] = e
    e.outgoing[None] = root

    cfg = context_to_cfg(root)
    blocks = {int(block.test.value): block for block in traverse_cfg_preorder(cfg)}
    adjacency = {
        identifier: {edge.cond: int(edge.dst.test.value) for edge in block.outgoing}
        for identifier, block in blocks.items()
    }

    assert adjacency == {
        0: {0: 1, 1: 2, None: 3},
        1: {None: 5},
        2: {None: 4},
        3: {None: 1},
        4: {None: 5},
        5: {None: 0},
    }
    assert all(len(blocks[identifier].outgoing) == len(edges) for identifier, edges in adjacency.items())
    assert all(not hasattr(context, "outgoing") for context in contexts)
