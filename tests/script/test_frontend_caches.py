"""Live constants and generic types keep their identity across builds. Unused ones can be collected."""

import gc
import weakref
from collections import UserString

from sonolus.script.array import Array
from sonolus.script.internal.constant import BasicConstantValue
from sonolus.script.internal.impl import validate_value
from sonolus.script.num import Num
from sonolus.script.record import Record
from tests.script.conftest import compile_fn


class _Tagged[Tag](Record):
    """A record whose type is parameterized on the class minted for its tag."""

    tag: Tag
    value: Num


def _make_caller():
    """Build a caller whose callee is a function object no other call to this can produce.

    Returns both, since the callee is the key its wrapped constant is cached under.
    """

    def callee():
        return 1.0

    def caller():
        return callee()

    return caller, callee


def test_repeated_compiles_do_not_accumulate_wrapped_constants():
    refs = []
    for _ in range(3):
        caller, callee = _make_caller()
        wrapped = BasicConstantValue.of(callee)
        compile_fn(caller)
        assert BasicConstantValue.of(callee) is wrapped
        refs.append(weakref.ref(type(wrapped)))
        del caller, callee, wrapped
    gc.collect()
    assert [ref() for ref in refs] == [None, None, None]


def test_a_constant_still_in_use_keeps_its_class_across_compiles():
    # The class is the constant's identity: a record generic over one is parameterized on it, and a value built
    # before a compile is matched and type-checked against values built after it.
    tagged = _Tagged("tag", 1)
    caller, _ = _make_caller()
    compile_fn(caller)
    gc.collect()
    assert type(_Tagged("tag", 1)) is type(tagged)


def test_generic_arguments_can_refer_back_to_the_parameterized_class():
    class Item(Record):
        value: Num

    Item.array = Array[Item, 3]
    Item.tagged = _Tagged[Item]
    item = weakref.ref(Item)
    del Item
    gc.collect()
    assert item() is None


def test_parameter_cache_preserves_private_record_fields():
    # A private field can have the same mangled name as the cache's own attributes.
    class ParameterizedClasses[T](Record):
        __key: T

        def key(self):
            return self.__key

    assert ParameterizedClasses[Num](3).key() == 3


def test_wrapped_constant_can_refer_back_to_its_wrapper():
    class Tag:
        __slots__ = ("wrapped",)

    tag = Tag()
    tag.wrapped = BasicConstantValue.of(tag)
    wrapper = weakref.ref(type(tag.wrapped))
    del tag
    gc.collect()
    assert wrapper() is None


def test_validating_none_uses_the_interned_constant():
    value = validate_value(None)
    assert value is BasicConstantValue.of(None)
    assert value._as_py_() is None


def test_constant_keys_compare_like_dictionary_keys():
    wrapped = BasicConstantValue.of("test tag")
    assert BasicConstantValue.of(UserString("test tag")) is wrapped
    nan = float("nan")
    assert BasicConstantValue.of(nan) is BasicConstantValue.of(nan)


def test_reentrant_parameterization_returns_one_class():
    inner = None
    constructing = False

    class Box[T](Record):
        value: T

        @classmethod
        def _validate_parameterized_(cls):
            nonlocal constructing, inner
            if not constructing:
                constructing = True
                inner = Box[Num]

    outer = Box[Num]
    assert outer is inner
    del inner
    gc.collect()
    assert Box[Num] is outer
