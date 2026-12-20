from math import ceil, floor, inf, trunc

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sonolus.script.array import Array
from tests.script.conftest import run_and_validate, run_compiled
from tests.script.test_dict import bb

ints = st.integers(min_value=-1000, max_value=1000)
floats = st.floats(min_value=-99999, max_value=99999, allow_nan=False, allow_infinity=False)


def test_num_basic():
    def fn():
        return 1

    assert run_and_validate(fn) == 1


def test_cancellation_depends_on_arithmetic_grouping():
    def fn():
        x = bb(1e20)
        return Array((1 + x) - 1e20, 1 + (x - 1e20))

    assert run_and_validate(fn) == Array(0, 1)


@given(n=floats)
def test_num_unary(n):
    def fn():
        plus = +n
        minus = -n
        return Array(plus, minus)

    assert run_and_validate(fn) == Array(+n, -n)


@given(
    a=floats,
    b=floats,
)
def test_num_comparison(a, b):
    def fn():
        lt = a < b
        le = a <= b
        eq = a == b
        ne = a != b
        ge = a >= b
        gt = a > b
        return Array(lt, le, eq, ne, ge, gt)

    assert run_and_validate(fn) == Array(a < b, a <= b, a == b, a != b, a >= b, a > b)


@pytest.mark.parametrize("bound", [inf, -inf])
def test_infinite_bounds(bound):
    def fn():
        x = bound if bb(True) else 2
        return Array(-2 * x, (1 - x) / 2, 3 / x, min(x, 4), x < 0)

    assert run_and_validate(fn) == Array(-bound, -bound, 0, min(bound, 4), bound < 0)


@pytest.mark.parametrize("bound", [inf, -inf])
@pytest.mark.parametrize("op", [floor, ceil, trunc, int, round])
def test_round_infinity(op, bound):
    def fn():
        return op(bound) == bound and op(bb(bound)) == bound

    assert run_compiled(fn)


@pytest.mark.parametrize("bound", [inf, -inf])
def test_round_infinity_with_digits(bound):
    def fn():
        return round(bound, 2) == bound and round(bb(bound), 2) == bound

    assert run_compiled(fn)


@pytest.mark.parametrize("bound", [inf, -inf])
@pytest.mark.parametrize("divisor", [1, -1, 2, -2])
def test_floor_division_with_infinity(bound, divisor):
    def fn():
        x = bb(bound)
        quotient = bound / divisor
        return bound // divisor == quotient and x // divisor == quotient and divisor // bound == 0 and divisor // x == 0

    assert run_compiled(fn)


def are_valid_pow_operands(a, b):
    if b > 10:
        # Avoid huge numbers
        return False
    if a < 0 and b % 1 != 0:
        # Avoid complex numbers
        return False
    if a == 0 and b <= 0:
        # Avoid division by zero
        return False
    if abs(a) < 1e-6 and b <= 0:
        # Avoid division by zero or by very small numbers
        return False
    if a < 1 and b < -10:  # ruff: ignore[needless-bool]
        # Avoid division by very small numbers
        return False
    return True


@given(
    a=floats,
    b=floats,
)
def test_num_binary(a, b):
    def fn():
        add = a + b
        sub = a - b
        mul = a * b
        div = a / b if abs(b) > 1e-6 else 0
        mod = a % b if abs(b) > 1e-6 else 0
        power = a**b if are_valid_pow_operands(a, b) else 0
        return Array(add, sub, mul, div, mod, power)

    assert run_and_validate(fn) == Array(
        a + b,
        a - b,
        a * b,
        a / b if abs(b) > 1e-6 else 0,
        a % b if abs(b) > 1e-6 else 0,
        a**b if are_valid_pow_operands(a, b) else 0,
    )


@given(
    a=ints,
    b=ints.filter(lambda x: x != 0),
)
def test_num_floordiv(a, b):
    # floordiv can behave weirdly with float operands due to precision issues, so
    # floor(a / b) may not equal a // b.
    def fn():
        return a // b

    assert run_and_validate(fn) == a // b


@given(
    a=floats,
    b=floats,
)
def test_num_augmented(a, b):
    def fn():
        add = a
        add += b
        sub = a
        sub -= b
        mul = a
        mul *= b
        div = a
        if b != 0:
            div /= b
        mod = a
        if b != 0:
            mod %= b
        power = a
        if are_valid_pow_operands(a, b):
            power **= b
        floordiv = a
        if b != 0:
            floordiv //= b
        return Array(add, sub, mul, div, mod, power, floordiv)

    assert run_and_validate(fn) == Array(
        a + b,
        a - b,
        a * b,
        a / b if b != 0 else a,
        a % b if b != 0 else a,
        a**b if are_valid_pow_operands(a, b) else a,
        a // b if b != 0 else a,
    )


# What we care about is that compiled behavior matches vanilla Python behavior
# So run_and_validate is more or less enough.


@given(n=ints)
def test_num_while_assignment(n):
    def fn():
        result = 0
        i = 0
        while i < n:
            result += i
            i += 1
        return result

    assert run_and_validate(fn) == sum(range(n))


@given(n=ints)
def test_num_while_else(n):
    def fn():
        result = 0
        i = 0
        while i < n:
            result += i
            i += 1
        result += 100
        return result

    assert run_and_validate(fn) == sum(range(n)) + 100


@given(
    a=ints,
    b=ints,
)
def test_num_while_break(a, b):
    def fn():
        result = 0
        i = 0
        while i < a:
            result += i
            i += 1
            if i == b:
                break
        else:
            result = -1
        return result

    run_and_validate(fn)


@given(
    a=ints,
    b=ints,
)
def test_num_while_continue(a, b):
    def fn():
        result = 0
        i = 0
        while i < a:
            i += 1
            if i == b:
                result += 100
                continue
            result += i - 1
        return result

    run_and_validate(fn)


def test_pow_zero_to_negative_exponent_does_not_crash_compiler():
    # 0 ** -1 raises ZeroDivisionError in Python; the frontend must defer the fold to a
    # runtime Op.Power (never executed here) instead of crashing the compiler while visiting
    # a runtime-guarded branch.
    def fn():
        result = 42
        if bb(0):  # runtime-false: the branch is compiled but never executed
            result = 0**-1
        return result

    assert run_and_validate(fn) == 42


def test_pow_negative_base_fractional_exponent_does_not_crash_compiler():
    # (-8.0) ** 0.5 is complex in Python; folding it would corrupt the IR, so defer to Op.Power.
    def fn():
        result = 42
        if bb(0):
            result = (-8.0) ** 0.5
        return result

    assert run_and_validate(fn) == 42


def test_pow_overflow_integral_base_does_not_crash_compiler():
    # 10.0 ** 400.0 overflows a float; the frontend must defer the fold to a runtime Op.Power
    # instead of crashing the compiler. An integral base must behave like a fractional one here.
    def fn():
        result = 42
        if bb(0):
            result = 10.0**400.0
        return result

    assert run_and_validate(fn) == 42


# The frontend defers an overflowing power to a runtime Op.Power, and IR constants are plain Python numbers, so
# this coerces to float and raises just as CPython's own `10.0 ** 400.0` does. run_and_validate is unusable for
# these because plain Python raises before the compiled side can be compared.
# Non-overflowing powers stay covered bit-for-bit by tests/backend/test_fold_kernels.py.


def test_overflowing_power_does_not_interpret_as_an_exact_integer():
    with pytest.raises(OverflowError):
        run_compiled(lambda: 10.0**400.0)


def test_overflowing_augmented_power_does_not_interpret_as_an_exact_integer():
    # `**=` lowers to the Op.SetPower family, which the same fix had to cover.
    def fn():
        result = bb(10.0)
        result **= 400.0
        return result

    with pytest.raises(OverflowError):
        run_compiled(fn)
