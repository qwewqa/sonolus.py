from typing import TypedDict

from sonolus.backend.node import EngineNode
from sonolus.backend.ops import Op


class ValueOutputNode(TypedDict):
    value: float


class FunctionOutputNode(TypedDict):
    func: str
    args: list[int]


class OutputNodeGenerator:
    nodes: list[ValueOutputNode | FunctionOutputNode]
    indexes: dict[int | float | tuple[Op | int, ...], int]

    def __init__(self):
        self.nodes = []
        self.indexes = {}

    def add(self, node: EngineNode) -> int:
        from sonolus.backend._opt.emit import add_output_node

        return add_output_node(node, self.nodes, self.indexes)

    def get(self):
        return self.nodes
