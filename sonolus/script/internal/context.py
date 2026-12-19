from __future__ import annotations

import struct
from collections.abc import Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, Self

from sonolus.backend.blocks import BLOCK_MEMORY_SIZES, BlockData, PlayBlock
from sonolus.backend.ir import IRConst, IRExpr, IRStmt
from sonolus.backend.mode import Mode
from sonolus.backend.optimize.flow import BasicBlock, FlowEdge
from sonolus.backend.place import (
    PREALLOCATED_TEMP_PLACE_COUNT,
    Block,
    BlockPlace,
    TempBlock,
    preallocated_temp_block_places,
)
from sonolus.backend.rom import ROM_ZERO_COUNT, ROM_ZERO_START
from sonolus.script.internal._context_state import ctx, set_ctx
from sonolus.script.internal.error import CompilationError
from sonolus.script.internal.value import Value

if TYPE_CHECKING:
    from sonolus.script.globals import _GlobalInfo, _GlobalPlaceholder
    from sonolus.script.project import BuildConfig

_compiler_internal_ = True

set_ctx(None)

_validate_value = None  # Lazily initialized to avoid a circular import
_IR_ZERO = IRConst(0)


@dataclass(frozen=True)
class DebugConfig:
    unchecked_reads: bool
    unchecked_writes: bool


_full_debug_config = DebugConfig(
    unchecked_reads=True,
    unchecked_writes=True,
)

_disabled_debug_config = DebugConfig(
    unchecked_reads=False,
    unchecked_writes=False,
)

_debug_config: DebugConfig = _disabled_debug_config


class RuntimeChecks(Enum):
    """Runtime error checking modes."""

    NONE = "none"
    """No runtime checks."""

    TERMINATE = "terminate"
    """Terminate on errors."""

    NOTIFY_AND_TERMINATE = "notify_and_terminate"
    """Log, debug pause, and terminate on errors."""


@dataclass
class FunctionVisitStatistics:
    total_time: int = 0
    own_time: int = 0
    call_count: int = 0


class ProjectContextState:
    rom: ReadOnlyMemory
    const_mappings: dict[Any, int]
    debug_str_mappings: dict[str, int]
    lock: Lock
    runtime_checks: RuntimeChecks
    visit_stats: dict[str, FunctionVisitStatistics]

    def __init__(
        self,
        rom: ReadOnlyMemory | None = None,
        const_mappings: dict[Any, int] | None = None,
        debug_str_mappings: dict[str, int] | None = None,
        runtime_checks: RuntimeChecks = RuntimeChecks.NONE,
    ):
        self.rom = ReadOnlyMemory() if rom is None else rom
        self.const_mappings = {} if const_mappings is None else const_mappings
        self.debug_str_mappings = {} if debug_str_mappings is None else debug_str_mappings
        self.lock = Lock()
        self.runtime_checks = runtime_checks
        self.visit_stats = {}

    @classmethod
    def from_build_config(
        cls,
        config: BuildConfig,
        rom: ReadOnlyMemory | None = None,
        const_mappings: dict[Any, int] | None = None,
        debug_str_mappings: dict[str, int] | None = None,
    ) -> Self:
        return cls(
            rom=rom,
            const_mappings=const_mappings,
            debug_str_mappings=debug_str_mappings,
            runtime_checks=config.runtime_checks,
        )


class ModeContextState:
    archetypes: dict[type, int]
    compile_time_only_archetypes: set[type]
    archetypes_by_name: dict[str, type]
    subclass_ids_cache: dict[type, list[int]]
    keys_by_archetype_id: Sequence[int]
    is_scored_by_archetype_id: Sequence[bool]
    archetype_mro_id_array_rom_indexes: Sequence[int] | None = None
    environment_mappings: dict[_GlobalInfo, int]
    environment_offsets: dict[Block, int]
    mode: Mode
    entity_memory_length: int
    entity_data_length: int
    entity_shared_memory_length: int
    lock: Lock

    def __init__(
        self,
        mode: Mode,
        archetypes: list[type] | None = None,
        entity_block_lengths: tuple[int, int, int] = (64, 32, 32),
    ):
        from sonolus.script.array import Array

        archetypes = [*archetypes] if archetypes is not None else []
        seen_archetypes = {*archetypes}
        compile_time_only_archetypes = set()
        for type_ in [*archetypes]:
            for entry in type_.mro():
                if getattr(entry, "_is_concrete_archetype_", False) and entry not in seen_archetypes:
                    archetypes.append(entry)
                    seen_archetypes.add(entry)
                    compile_time_only_archetypes.add(entry)
        self.archetypes = {type_: idx for idx, type_ in enumerate(archetypes)}
        self.compile_time_only_archetypes = compile_time_only_archetypes
        self.archetypes_by_name = {type_.name: type_ for type_, _ in self.archetypes.items()}  # type: ignore
        self.subclass_ids_cache = {}
        self.keys_by_archetype_id = (
            Array(*((getattr(a, "_key_", -1)) for a in archetypes)) if archetypes else Array[int, Literal[0]]()
        )
        self.is_scored_by_archetype_id = (
            Array(*((getattr(a, "_is_scored_", False)) for a in archetypes))
            if archetypes
            else Array[bool, Literal[0]]()
        )
        self.environment_mappings = {}
        self.environment_offsets = {}
        self.mode = mode
        self.entity_memory_length, self.entity_data_length, self.entity_shared_memory_length = entity_block_lengths
        self.lock = Lock()

    def _init_archetype_mro_info(self, rom: ReadOnlyMemory):
        from sonolus.script.array import Array
        from sonolus.script.num import Num

        with self.lock:
            if self.archetype_mro_id_array_rom_indexes is not None:
                return
            archetype_mro_id_values = []
            archetype_mro_id_offsets = []
            for type_ in self.archetypes:
                mro_ids = [self.archetypes[entry] for entry in type_.mro() if entry in self.archetypes]
                archetype_mro_id_offsets.append(len(archetype_mro_id_values))
                archetype_mro_id_values.append(len(mro_ids))
                archetype_mro_id_values.extend(mro_ids)
            archetype_mro_id_array_place = rom[tuple(archetype_mro_id_values)]

            archetype_mro_id_rom_indexes = Array[int, len(archetype_mro_id_offsets)]._with_value(
                [Num._accept_(offset + archetype_mro_id_array_place.index) for offset in archetype_mro_id_offsets]
            )
            self.archetype_mro_id_array_rom_indexes = archetype_mro_id_rom_indexes


class CallbackContextState:
    callback: str
    used_names: dict[str, int]
    debug_stack: list[str]
    no_eval: bool
    visitor_own_time: int
    is_in_generator: bool
    next_runtime_owner_id: int
    iterator_owner_checks_disabled: bool

    def __init__(self, callback: str, no_eval: bool = False):
        self.callback = callback
        self.used_names = {}
        self.debug_stack = []
        self.no_eval = no_eval
        self.visitor_own_time = 0
        self.is_in_generator = False
        self.next_runtime_owner_id = 1
        self.iterator_owner_checks_disabled = False


def _describe_global(value: _GlobalInfo | _GlobalPlaceholder) -> str:
    """Name a global for an error message."""
    name = getattr(value, "name", None)
    return name if name is not None else value.type.__name__


class Context:
    __slots__ = (
        "__weakref__",
        "callback_state",
        "live",
        "loop_conflict_candidates",
        "loop_variables",
        "mode_state",
        "outgoing",
        "project_state",
        "scope",
        "statements",
        "test",
    )

    project_state: ProjectContextState
    mode_state: ModeContextState
    callback_state: CallbackContextState
    statements: list[IRStmt]
    test: IRExpr
    outgoing: dict[float | None, Context]
    scope: Scope
    loop_variables: dict[str, ValueBinding]  # Initialized only on prepared loop headers.
    live: bool
    loop_conflict_candidates: list[str] | None

    def __init__(
        self,
        project_state: ProjectContextState,
        mode_state: ModeContextState,
        callback_state: CallbackContextState,
        scope: Scope | None = None,
        live: bool = True,
    ):
        self.project_state = project_state
        self.mode_state = mode_state
        self.callback_state = callback_state
        self.statements = []
        self.test = _IR_ZERO
        self.outgoing = {}
        self.scope = scope if scope is not None else Scope()
        self.loop_conflict_candidates = None
        self.live = live

    @property
    def rom(self) -> ReadOnlyMemory:
        return self.project_state.rom

    @property
    def blocks(self) -> type[Block]:
        return self.mode_state.mode.blocks

    @property
    def callback(self) -> str:
        return self.callback_state.callback

    @property
    def used_names(self) -> dict[str, int]:
        return self.callback_state.used_names

    @property
    def no_eval(self) -> bool:
        return self.callback_state.no_eval

    def _is_block_accessible(self, block: Block, callback: str, writable: bool) -> bool:
        """Whether `callback` may read (or write, if `writable`) `block` in the current mode."""
        block_perms = self.mode_state.mode.blocks(block)
        return callback in (block_perms.writable if writable else block_perms.readable)

    def check_readable(self, place: BlockPlace):
        if _debug_config.unchecked_reads:
            return
        callback = self.callback_state.callback
        if not callback:
            return
        block = place.block
        if isinstance(block, BlockData) and not self._is_block_accessible(block, callback, False):
            raise RuntimeError(f"Block {block} is not readable in {callback}")

    def check_writable(self, place: BlockPlace):
        if _debug_config.unchecked_writes:
            return
        callback = self.callback_state.callback
        if not callback:
            return
        block = place.block
        if isinstance(block, BlockData) and not self._is_block_accessible(block, callback, True):
            raise RuntimeError(f"Block {block} is not writable in {callback}")

    def is_readable(self, place: BlockPlace) -> bool:
        if debug_config().unchecked_reads:
            return True
        callback = self.callback
        return callback and self._is_block_accessible(place.block, callback, False)

    def is_writable(self, place: BlockPlace) -> bool:
        if debug_config().unchecked_writes:
            return True
        callback = self.callback
        return callback and self._is_block_accessible(place.block, callback, True)

    def add_statement(self, statement: IRStmt):
        if not self.live:
            return
        self.statements.append(statement)

    def add_statements(self, *statements: IRStmt):
        if self.live:
            self.statements.extend(statements)

    def alloc(self, name: str | None = None, size: int = 1) -> BlockPlace:
        if size == 0:
            return BlockPlace(TempBlock(name or "e", 0), 0)
        name = name or ("v" if size == 1 else "a")
        num = self._get_alloc_number(name)
        if name == "v" and num < PREALLOCATED_TEMP_PLACE_COUNT:
            return preallocated_temp_block_places[num]
        return BlockPlace(TempBlock(f"{name}{num}", size), 0)

    def _get_alloc_number(self, name: str) -> int:
        used_names = self.callback_state.used_names
        num = used_names.get(name, 0) + 1
        used_names[name] = num
        return num

    def allocate_runtime_owner_id(self) -> int:
        result = self.callback_state.next_runtime_owner_id
        if result > 1 << 24:
            raise RuntimeError("Too many runtime ownership sites in one callback")
        self.callback_state.next_runtime_owner_id += 1
        return result

    def save_alloc_state(self) -> dict[str, int]:
        return self.used_names.copy()

    def restore_alloc_state(self, state: dict[str, int]):
        self.callback_state.used_names = state.copy()

    def copy_with_scope(self, scope: Scope) -> Context:
        return Context(self.project_state, self.mode_state, self.callback_state, scope, self.live)

    def branch(self, condition: float | None):
        assert condition not in self.outgoing
        result = self.copy_with_scope(self.scope.copy())
        self.outgoing[condition] = result
        return result

    def branch_with_scope(self, condition: float | None, scope: Scope):
        assert condition not in self.outgoing
        result = self.copy_with_scope(scope)
        self.outgoing[condition] = result
        return result

    def new_disconnected(self):
        return self.copy_with_scope(self.scope.copy())

    def new_empty_disconnected(self):
        return self.copy_with_scope(Scope())

    def into_dead(self):
        """Create a new context for code that is unreachable, like after a return statement."""
        result = self.copy_with_scope(self.scope.copy())
        result.live = False
        return result

    def prepare_loop_header(self, to_merge: Set[str]) -> Context:
        # to_merge contains names written in the loop's repeated region, excluding the iterable and else block.
        # In the header we merge value types (allocating a fresh slot and copying the value in)
        # and re-bind reference types as loop variables (rebind conflicts are checked once the loop
        # is closed, in check_loop_conflicts).
        # structure is self -> header -> body (continue -> header) | exit
        assert len(self.outgoing) == 0
        header = self.branch(None)
        header.loop_variables = {}
        for name in sorted(to_merge):
            binding = self.scope.get_binding(name)
            if not isinstance(binding, ValueBinding):
                continue
            value = binding.value
            type_ = type(value)
            if type_._is_value_type_():
                target_value = type_._from_place_(header.alloc(size=type_._size_()))
                with using_ctx(self):
                    target_value._set_(value)
                loop_binding = ValueBinding(target_value)
                header.scope.set_binding(name, loop_binding)
                header.loop_variables[name] = loop_binding
            else:
                loop_binding = ValueBinding(value)
                # A read inside this loop increments loop_binding, which an enclosing loop's header
                # does not hold. Link it forward so that header's check still sees the read.
                if binding.merged_into is None:
                    binding.merged_into = [loop_binding]
                else:
                    binding.merged_into.append(loop_binding)
                header.scope.set_binding(name, loop_binding)
                header.loop_variables[name] = loop_binding
        return header

    def branch_to_loop_header(self, header: Self):
        if not self.live:
            return
        assert len(self.outgoing) == 0
        self.outgoing[None] = header
        values = {}
        for name, binding in header.loop_variables.items():
            target_value = binding.value
            with using_ctx(self):
                if type(target_value)._is_value_type_():
                    value = self.scope.get_value(name)
                    # We make this call to _get_readonly_() to ensure that we're reading the value at this
                    # point in time specifically, since _get_readonly_ will make a copy if the value is
                    # e.g. a Num backed by a TempBlock which could be mutated.
                    values[name] = value._get_readonly_()
        for name, binding in header.loop_variables.items():
            target_value = binding.value
            with using_ctx(self):
                if type(target_value)._is_value_type_():
                    value = values[name]
                    value = type(target_value)._accept_(value)
                    target_value._set_(value)
                else:
                    incoming = self.scope.bindings.get(name)
                    if incoming is None or incoming.__class__ is not ValueBinding or incoming.value is not target_value:
                        # Recorded rather than raised: a read later in the body is not traced yet.
                        # Read from bindings rather than through the scope, so this does not count
                        # as a read and does not raise on an already conflicting name.
                        candidates = header.loop_conflict_candidates
                        if candidates is None:
                            header.loop_conflict_candidates = [name]
                        else:
                            candidates.append(name)

    def check_loop_conflicts(self, exit_ctx: Context | None = None, break_ctxs: Sequence[Context] = ()):
        """Handle every loop variable a back edge re-bound, once the loop is closed.

        Called on the header rather than at each back edge, which would miss a read after it. A
        re-bound variable the body also read is an error. Otherwise each exit still holding the
        header's binding is re-bound to a ConflictBinding, so a read after the loop is that same
        error rather than a silent read of the value the loop was entered with. An exit holding
        anything else assigned the name on the way out, which is what Python leaves there too.

        `exit_ctx` is the fallthrough exit, which a statically true test does not have.
        """
        candidates = self.loop_conflict_candidates
        if candidates is None:
            return
        self.loop_conflict_candidates = None
        exits = break_ctxs if exit_ctx is None else [exit_ctx, *break_ctxs]
        loop_variables = self.loop_variables
        for name in candidates:
            loop_binding = loop_variables[name]
            if _binding_was_read(loop_binding):
                raise RuntimeError(f"Variable '{name}' may have conflicting definitions between loop iterations")
            entry_binding_ids = _binding_and_descendants(loop_binding)
            for exit_context in exits:
                bindings = exit_context.scope.bindings
                binding = bindings.get(name)
                if binding is not None and id(binding) in entry_binding_ids:
                    bindings[name] = ConflictBinding()

    def map_constant(self, value: Any) -> int:
        with self.project_state.lock:
            const_mappings = self.project_state.const_mappings
            if value not in const_mappings:
                const_mappings[value] = len(const_mappings)
            return const_mappings[value]

    def map_debug_message(self, message: str) -> int:
        with self.project_state.lock:
            message_with_trace = "\n".join([*self.callback_state.debug_stack, message])
            debug_str_mappings = self.project_state.debug_str_mappings
            if message_with_trace not in debug_str_mappings:
                debug_str_mappings[message_with_trace] = len(debug_str_mappings) + 1
            return debug_str_mappings[message_with_trace]

    def get_global_base(self, value: _GlobalInfo | _GlobalPlaceholder) -> BlockPlace:
        with self.mode_state.lock:
            block = value.blocks.get(self.mode_state.mode)
            if block is None:
                message = f"Global {_describe_global(value)} is not available in '{self.mode_state.mode.name}' mode"
                available = ", ".join(mode.name for mode in value.blocks)
                if available:
                    message = f"{message}, only in {available}"
                raise RuntimeError(message)
            if value not in self.mode_state.environment_mappings:
                if value.offset is None:
                    offset = self.mode_state.environment_offsets.get(block, 0)
                    new_size = offset + value.size
                    capacity = BLOCK_MEMORY_SIZES.get(block)
                    if capacity is not None and new_size > capacity:
                        raise CompilationError(
                            f"The {block} memory block exceeded its maximum size in "
                            f"{self.mode_state.mode.name} mode: {new_size} values are used, but the maximum "
                            f"is {capacity}. Reduce the amount of data stored in {block}."
                        )
                    self.mode_state.environment_mappings[value] = offset
                    self.mode_state.environment_offsets[block] = new_size
                else:
                    self.mode_state.environment_mappings[value] = value.offset
            return BlockPlace(block, self.mode_state.environment_mappings[value])

    @classmethod
    def meet(cls, contexts: list[Context]) -> Context:
        if not contexts:
            raise RuntimeError("Cannot meet empty list of contexts")
        if not any(context.live for context in contexts):
            return contexts[0].into_dead()
        contexts = [context for context in contexts if context.live]
        assert not any(context.outgoing for context in contexts)
        if len(contexts) == 1:
            # A single live predecessor has nothing to merge; continue directly in it
            # instead of minting an empty pass-through block + edge that the optimizer
            # would collapse anyway.
            return contexts[0]
        target = contexts[0].copy_with_scope(Scope())
        Scope.apply_merge(target, contexts)
        for context in contexts:
            context.outgoing[None] = target
        return target

    def get_archetype_mro_id_array(self, archetype_id: int) -> Sequence[int]:
        from sonolus.script.containers import ArrayPointer
        from sonolus.script.num import Num
        from sonolus.script.pointer import _deref

        self.mode_state._init_archetype_mro_info(self.rom)
        rom_index = self.mode_state.archetype_mro_id_array_rom_indexes[archetype_id]
        return ArrayPointer[int](_deref(self.blocks.EngineRom, rom_index, Num), self.blocks.EngineRom, rom_index + 1)


@contextmanager
def using_ctx(value: Context | None):
    old_value = set_ctx(value)
    try:
        yield
    finally:
        set_ctx(old_value)


@contextmanager
def disable_iterator_owner_checks():
    context = ctx()
    if not context:
        yield
        return
    state = context.callback_state
    previous = state.iterator_owner_checks_disabled
    state.iterator_owner_checks_disabled = True
    try:
        yield
    finally:
        state.iterator_owner_checks_disabled = previous


# The largest finite value a 32-bit float can hold.
_F32_MAX = 3.4028234663852886e38


class ReadOnlyMemory:
    values: list[float]
    indexes: dict[tuple[float, ...], int]
    _lock: Lock

    def __init__(self):
        self.values = [
            float("nan"),
            float("inf"),
            float("-inf"),
            *([0.0] * ROM_ZERO_COUNT),
        ]
        assert len(self.values) == ROM_ZERO_START + ROM_ZERO_COUNT
        self.indexes = {}
        self._lock = Lock()

    def __getitem__(self, item: tuple[float, ...]) -> BlockPlace:
        with self._lock:
            if item not in self.indexes:
                # struct.pack is what packages the rom, so probing with it rejects exactly the values
                # packaging would abort on, at a point where the visitor can attach a source location. A slot
                # holding anything but a number is left for packaging to reject as it does today.
                for value in item:
                    if isinstance(value, float | int) and abs(value) > _F32_MAX:
                        try:
                            struct.pack("<f", value)
                        except (OverflowError, struct.error):
                            # float(): anything out of f32 range is integral in f64, so Num._as_py_ has already
                            # widened it to an int, and a 1e39 literal would otherwise report as 39 digits.
                            raise ValueError(
                                f"Value {float(value)} is out of range for engine data, "
                                f"which is stored as 32-bit floats"
                            ) from None
                index = len(self.values)
                self.indexes[item] = index
                self.values.extend(item)
            else:
                index = self.indexes[item]
            return BlockPlace(self.block, index)

    @property
    def block(self) -> Block:
        context = ctx()
        if context:
            return context.blocks.EngineRom
        else:
            return PlayBlock.EngineRom

    def get_value(self, index: int) -> float:
        with self._lock:
            if index < 0 or index >= len(self.values):
                raise IndexError(f"Index {index} out of bounds for ReadOnlyMemory")
            return self.values[index]


@contextmanager
def enable_debug(config: DebugConfig | None = None):
    global _debug_config  # ruff: ignore[global-statement]
    if config is None:
        config = _full_debug_config
    old_config = _debug_config
    _debug_config = config
    try:
        yield
    finally:
        _debug_config = old_config


def debug_config() -> DebugConfig:
    return _debug_config


@dataclass(slots=True)
class ValueBinding:
    value: Value
    read_count: int = 0
    # Bindings a merge or loop header created from this one over the same value object. A read
    # through one increments only that object, so read checks have to follow these edges.
    merged_into: list[ValueBinding] | None = None


def _binding_was_read(binding: ValueBinding) -> bool:
    if binding.read_count > 0:
        return True
    if not binding.merged_into:
        return False
    # Key the visited set by id: ValueBinding is an unhashable mutable dataclass, and every
    # object reached here is kept alive by the stack and the edges themselves.
    seen = {id(binding)}
    stack = [*binding.merged_into]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if current.read_count > 0:
            return True
        if current.merged_into:
            stack.extend(current.merged_into)
    return False


def _binding_and_descendants(binding: ValueBinding) -> set[int]:
    """Collect the id of `binding` and of every binding a merge or a nested loop header derived from it.

    Every binding along those edges holds this binding's value object, so a scope holding any of
    them holds the value the loop was entered with. Keyed by id for the reason _binding_was_read is,
    and safely: the edges keep everything reachable alive, so no id can be recycled under the set.
    """
    result = {id(binding)}
    if not binding.merged_into:
        return result
    stack = [*binding.merged_into]
    while stack:
        current = stack.pop()
        if id(current) in result:
            continue
        result.add(id(current))
        if current.merged_into:
            stack.extend(current.merged_into)
    return result


@dataclass(slots=True)
class ConflictBinding:
    pass


@dataclass(slots=True)
class EmptyBinding:
    pass


Binding = ValueBinding | ConflictBinding | EmptyBinding

_EMPTY_BINDING = EmptyBinding()


class Scope:
    __slots__ = ("__weakref__", "bindings")

    bindings: dict[str, Binding]

    def __init__(self, bindings: dict[str, Binding] | None = None):
        self.bindings = bindings or {}

    def get_binding(self, name: str) -> Binding:
        return self.bindings.get(name, _EMPTY_BINDING)

    def set_binding(self, name: str, binding: Binding):
        self.bindings[name] = binding

    def get_value(self, name: str) -> Value | Any:
        binding = self.get_binding(name)
        match binding:
            case ValueBinding() as b:
                # we don't need to call _get_() here because _set_() is never called where it could be a problem
                b.read_count += 1
                return b.value
            case ConflictBinding():
                raise RuntimeError(
                    f"Binding '{name}' has multiple conflicting definitions or may not be guaranteed to be defined"
                )
            case EmptyBinding():
                raise RuntimeError(f"Binding '{name}' is not defined")

    def take_value(self, name: str) -> Value:
        """Read a private expression result once so later branches do not keep copying it."""
        value = self.get_value(name)
        self.delete_binding(name)
        return value

    def set_value(self, name: str, value: Any):
        if isinstance(value, Value):
            self.bindings[name] = ValueBinding(value)
            return
        global _validate_value  # ruff: ignore[global-statement]
        if _validate_value is None:
            from sonolus.script.internal.impl import validate_value

            _validate_value = validate_value
        self.bindings[name] = ValueBinding(_validate_value(value))

    def delete_binding(self, name: str):
        del self.bindings[name]

    def copy(self) -> Scope:
        return Scope(self.bindings.copy())

    @classmethod
    def apply_merge(cls, target: Context, incoming: list[Context]):
        if not incoming:
            return
        if len(incoming) == 2:  # noqa: PLR1702
            first_bindings = incoming[0].scope.bindings
            second_bindings = incoming[1].scope.bindings
            target_bindings = target.scope.bindings
            # Snapshot keys in first-seen order before value-protocol hooks can add or remove source bindings.
            keys = dict(first_bindings)
            keys.update(second_bindings)
            for key in keys:
                first = first_bindings.get(key, _EMPTY_BINDING)
                second = second_bindings.get(key, _EMPTY_BINDING)
                if second is first:
                    if isinstance(first, ValueBinding):
                        target_bindings[key] = first
                    else:
                        target_bindings[key] = ConflictBinding()
                    continue
                if not isinstance(first, ValueBinding) or not isinstance(second, ValueBinding):
                    target_bindings[key] = ConflictBinding()
                    continue
                first_value = first.value
                second_value = second.value
                if first_value is second_value:
                    # Link source bindings to merged so loop checks see reads through the new binding.
                    # Keep links one-way so earlier source reads do not count as reads of merged.
                    merged = ValueBinding(first_value)
                    if not type(first_value)._is_value_type_():
                        for binding in (first, second):
                            if binding.merged_into is None:
                                binding.merged_into = [merged]
                            else:
                                binding.merged_into.append(merged)
                    target_bindings[key] = merged
                    continue
                types = {type(first_value), type(second_value)}
                if len(types) > 1:
                    target_bindings[key] = ConflictBinding()
                    continue
                values = [first_value, second_value]
                common_type: type[Value] = types.pop()
                with using_ctx(target):
                    target_value = common_type._get_merge_target_(values)
                if target_value is not NotImplemented:
                    for inc, value in zip(incoming, values, strict=True):
                        with using_ctx(inc):
                            target_value._set_(value)
                    target.scope.set_value(key, target_value)
                else:
                    target_bindings[key] = ConflictBinding()
            return
        bindings_by_source = [context.scope.bindings for context in incoming]
        first_bindings = bindings_by_source[0]
        rest_bindings = bindings_by_source[1:]
        target_bindings = target.scope.bindings
        # Snapshot keys in first-seen order before value-protocol hooks can add or remove source bindings.
        keys: dict[str, Binding] = {}
        for bindings in bindings_by_source:
            keys.update(bindings)
        for key in keys:
            first = first_bindings.get(key, _EMPTY_BINDING)
            for bindings in rest_bindings:
                if bindings.get(key, _EMPTY_BINDING) is not first:
                    break
            else:
                # Preserve identity with header.loop_variables so loop conflict checks see reads through this merge.
                if isinstance(first, ValueBinding):
                    target_bindings[key] = first
                else:
                    target_bindings[key] = ConflictBinding()
                continue
            bindings = [source.get(key, _EMPTY_BINDING) for source in bindings_by_source]
            if not all(isinstance(binding, ValueBinding) for binding in bindings):
                target_bindings[key] = ConflictBinding()
                continue
            values = [binding.value for binding in bindings]
            if len({id(value) for value in values}) == 1:
                # Link source bindings to merged so loop checks see reads through the new binding.
                # Keep links one-way so earlier source reads do not count as reads of merged.
                first_value = values[0]
                merged = ValueBinding(first_value)
                if not type(first_value)._is_value_type_():
                    for binding in bindings:
                        if binding.merged_into is None:
                            binding.merged_into = [merged]
                        else:
                            binding.merged_into.append(merged)
                target_bindings[key] = merged
                continue
            types = {type(value) for value in values}
            if len(types) > 1:
                target_bindings[key] = ConflictBinding()
                continue
            common_type: type[Value] = types.pop()
            with using_ctx(target):
                target_value = common_type._get_merge_target_(values)
            if target_value is not NotImplemented:
                for inc, value in zip(incoming, values, strict=True):
                    with using_ctx(inc):
                        target_value._set_(value)
                target.scope.set_value(key, target_value)
                continue
            else:
                target_bindings[key] = ConflictBinding()
                continue


def _new_cfg_block(statements, test) -> BasicBlock:
    # These transient blocks never reach connect_to, so their consumers do not need an incoming set.
    block = BasicBlock.__new__(BasicBlock)
    block.phis = {}
    block.statements = statements
    block.test = test
    block.incoming = None
    block.outgoing = set()
    return block


def context_to_cfg(context: Context) -> BasicBlock:
    result = _new_cfg_block(context.statements, context.test)
    blocks = {context: result}
    queue = [context]
    while queue:
        current = queue.pop()
        current_block = blocks[current]
        current_outgoing = current_block.outgoing
        for condition, target in current.outgoing.items():
            target_block = blocks.get(target)
            if target_block is None:
                target_block = _new_cfg_block(target.statements, target.test)
                blocks[target] = target_block
                queue.append(target)
            current_outgoing.add(FlowEdge(current_block, target_block, condition))
    for current in blocks:
        # Break cycles so memory can be cleaned without gc
        del current.outgoing
    return result
