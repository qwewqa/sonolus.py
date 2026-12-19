import math

import pytest

from sonolus.backend.node import FunctionNode
from sonolus.backend.ops import Op
from sonolus.build.node import OutputNodeGenerator


def test_deep_callback_uses_postorder_without_recursing():
    node = FunctionNode(Op.Random, (2, 3))
    for _ in range(4000):
        node = FunctionNode(Op.Subtract, (2, node))

    generator = OutputNodeGenerator()
    assert generator.add(node) == 4002
    assert generator.get()[2] == {"func": "Random", "args": [0, 1]}
    assert generator.get()[-1] == {"func": "Subtract", "args": [0, 4001]}


def test_independent_callbacks_share_structure_and_keep_both_references():
    def callback():
        node = FunctionNode(Op.Random, (0, 1))
        for _ in range(18):
            node = FunctionNode(Op.Add, (node, node))
        return node

    generator = OutputNodeGenerator()
    assert generator.add(callback()) == 20
    assert generator.add(callback()) == 20
    assert len(generator.get()) == 21
    for i in range(3, 21):
        assert generator.get()[i] == {"func": "Add", "args": [i - 1, i - 1]}


def test_shared_expression_does_not_revisit_leaves_for_every_path():
    visits = 0

    class CountedInt(int):
        def __hash__(self):
            nonlocal visits
            visits += 1
            return super().__hash__()

    node = FunctionNode(Op.Abs, (CountedInt(3),))
    for _ in range(12):
        node = FunctionNode(Op.Add, (node, node))
    generator = OutputNodeGenerator()
    generator.add(node)
    # There are 4096 paths to the leaf and only 14 distinct nodes.
    assert visits <= len(generator.get())


def test_numeric_equality_keeps_first_representation_and_argument_order():
    generator = OutputNodeGenerator()
    assert generator.add(FunctionNode(Op.Subtract, (-0.0, 1))) == 2
    assert generator.add(FunctionNode(Op.Subtract, (0, 1.0))) == 2
    assert generator.add(FunctionNode(Op.Subtract, (1, 0))) == 3
    zero, one, *rest = generator.get()
    assert math.copysign(1, zero["value"]) == -1
    assert type(one["value"]) is int
    assert rest == [{"func": "Subtract", "args": [0, 1]}, {"func": "Subtract", "args": [1, 0]}]


def test_tuple_leaf_cannot_alias_a_structural_key():
    generator = OutputNodeGenerator()
    generator.add(5)
    with pytest.raises(TypeError, match="numeric"):
        generator.add((Op.Abs, 0))
    assert generator.add(FunctionNode(Op.Abs, (5,))) == 1
    assert generator.get()[1] == {"func": "Abs", "args": [0]}
