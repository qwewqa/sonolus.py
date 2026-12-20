import numpy as np

from sonolus.backend.interpret import Interpreter


class Float32Interpreter(Interpreter):
    """Round scalar results, reduction steps and memory accesses to float32."""

    def run(self, node):
        return np.float32(super().run(node))

    def reduce_args(self, args, operator):
        return super().reduce_args(args, lambda a, b: np.float32(operator(a, b)))

    def get(self, block, index):
        return np.float32(super().get(block, index))

    def set(self, block, index, value):
        return super().set(block, index, np.float32(value))
