"""LoopForest unit tests (``analysis.loops_debug``).

Direct unit coverage of the loop forest (parent / loop_depth / innermost / body)
and the ``crosses_loop`` treeify query, mirroring the dominators tests in
test_ssa.py. Block ids are arena reverse-postorder ids; ``loops`` entries are
``(header, parent, loop_depth, sorted body block ids)``.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from sonolus.backend._opt import analysis  # ruff: ignore[import-private-name]
from sonolus.backend.ir import IRGet
from sonolus.backend.optimize.flow import BasicBlock
from sonolus.backend.place import BlockPlace, TempBlock


def _sc(name: str) -> BlockPlace:
    return BlockPlace(TempBlock(name, 1), 0, 0)


def _nested_two_loops() -> BasicBlock:
    # entry(0) -> outer(1); outer loops over inner(2) self-loop -> after_inner(3)
    # -> back to outer; outer exits to exit(4). Inner is a nested loop inside outer.
    entry = BasicBlock()
    outer = BasicBlock(test=IRGet(_sc("i")))
    inner = BasicBlock(test=IRGet(_sc("j")))
    after_inner = BasicBlock()
    exit_b = BasicBlock()
    entry.connect_to(outer, None)
    outer.connect_to(inner, None)  # enter the inner loop
    outer.connect_to(exit_b, 0)  # exit the outer loop
    inner.connect_to(inner, None)  # inner self back-edge
    inner.connect_to(after_inner, 0)
    after_inner.connect_to(outer, None)  # outer back-edge
    return entry


def _shared_header_two_latch() -> BasicBlock:
    # entry(0) -> h(1); h -> a(2); a -> h (latch 1); a -> b(3); b -> h (latch 2);
    # h -> exit(4). Two back-edges share the header h, so both latches belong to
    # ONE merged natural loop.
    entry = BasicBlock()
    h = BasicBlock(test=IRGet(_sc("c")))
    a = BasicBlock(test=IRGet(_sc("d")))
    b = BasicBlock()
    exit_b = BasicBlock()
    entry.connect_to(h, None)
    h.connect_to(a, None)
    h.connect_to(exit_b, 0)
    a.connect_to(h, 0)  # latch 1
    a.connect_to(b, None)
    b.connect_to(h, None)  # latch 2
    return entry


def test_loop_queries_validate_block_ids():
    with pytest.raises(IndexError):
        analysis.LoopForest().crosses_loop_q(0, 0)
    crosses = analysis.loops_debug(BasicBlock())["crosses"]
    for invalid in (-1, 1):
        with pytest.raises(IndexError):
            crosses(invalid, 0)
        with pytest.raises(IndexError):
            crosses(0, invalid)


def test_nested_two_loops_forest():
    d = analysis.loops_debug(_nested_two_loops())
    assert d["n_loops"] == 2
    # (header, parent, loop_depth, body): outer is a top-level loop; inner nests in it.
    assert d["loops"] == [(1, -1, 1, [1, 2, 3]), (2, 0, 2, [2])]
    assert d["depth"] == {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}
    assert d["innermost"] == {0: -1, 1: 0, 2: 1, 3: 0, 4: -1}


def test_shared_header_two_latch_merges_to_one_loop():
    d = analysis.loops_debug(_shared_header_two_latch())
    # Both back-edges target the same header, so there is a single merged loop
    # spanning the header, the mid block, and the second latch.
    assert d["n_loops"] == 1
    assert d["loops"] == [(1, -1, 1, [1, 2, 3])]


def test_crosses_loop_pinning():
    crosses = analysis.loops_debug(_nested_two_loops())["crosses"]
    # def before the loops, use inside the inner body -> crosses a loop boundary.
    assert crosses(0, 2) is True
    # def and use in the same innermost loop -> does not cross.
    assert crosses(2, 2) is False
    # neither endpoint is in any loop -> does not cross.
    assert crosses(0, 4) is False


def test_irreducible_cycle_keeps_sibling_self_loops_separate():
    # Neither side dominates the other. The two self-loops have a common
    # outer loop, but there is no natural loop for the two-entry cycle.
    entry, outer, left, right, latch, exit_block = (BasicBlock() for _ in range(6))
    entry.connect_to(outer, None)
    outer.test = IRGet(_sc("first"))
    outer.connect_to(left, 0)
    outer.connect_to(right, None)
    for block, other in ((left, right), (right, left)):
        block.test = IRGet(_sc("step"))
        block.connect_to(block, 0)
        block.connect_to(other, 1)
        block.connect_to(latch, None)
    latch.test = IRGet(_sc("again"))
    latch.connect_to(outer, None)
    latch.connect_to(exit_block, 0)

    forest = analysis.loops_debug(entry)
    assert forest["loops"] == [(1, -1, 1, [1, 2, 3, 4]), (2, 0, 2, [2]), (3, 0, 2, [3])]
    assert forest["crosses"](2, 3)
    assert forest["crosses"](3, 2)
    assert not forest["crosses"](3, 4)


def test_loop_members_follow_block_order_across_words():
    # The backward walk finds the header's word, then the latch's, then
    # the middle word. LICM needs values in forward order across all three.
    entry = BasicBlock()
    blocks = [BasicBlock() for _ in range(130)]
    entry.connect_to(blocks[0], None)
    for block, successor in pairwise(blocks):
        block.connect_to(successor, None)
    blocks[-1].test = IRGet(_sc("again"))
    blocks[-1].connect_to(blocks[0], None)
    blocks[-1].connect_to(BasicBlock(), 0)
    assert analysis.loops_debug(entry)["loops"] == [(1, -1, 1, list(range(1, 131)))]
