"""Opt-in compile-stage timing.

Accumulates wall time for named stages of compilation, including frontend tracing,
optimizer pipeline stages, and emission. The recorded stages are intentionally
coarse and do not correspond one-to-one with individual optimizer passes.

Enable with `SONOLUS_OPT_PROFILE=1` before import, the CLI `--profile` flag, or `enable()`.
When profiling is disabled, instrumented paths still test `enabled` but skip the
clock reads and recording.

The accumulator is process-global and is not isolated between concurrent callers.
Use `collect(callbacks=True)` to include callback timings and graph sizes for one build.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter_ns

enabled: bool = os.environ.get("SONOLUS_OPT_PROFILE") == "1"

# stage name -> [total_ns, call_count]. Insertion order is preserved for stable
# reporting; it reflects first-touch order, not hash order.
_stages: dict[str, list[int]] = {}
_callbacks: list[dict] | None = None
_current: dict | None = None


def enable() -> None:
    """Turn on stage timing until disabled."""
    global enabled  # ruff: ignore[global-statement]
    enabled = True


def reset() -> None:
    """Clear all accumulated stage timings."""
    _stages.clear()
    if _callbacks is not None:
        _callbacks.clear()


@contextmanager
def collect(*, callbacks: bool = False) -> Iterator[None]:
    """Profile a single build. Read `summary()` inside the scope."""
    global enabled, _stages, _callbacks, _current  # ruff: ignore[global-statement]
    previous = enabled, _stages, _callbacks, _current
    enabled, _stages, _callbacks, _current = True, {}, [] if callbacks else None, None
    try:
        yield
    finally:
        enabled, _stages, _callbacks, _current = previous


@contextmanager
def callback(mode: str, archetype: str | None, name: str) -> Iterator[dict[str, int] | None]:
    """Group stage samples for one callback and provide a destination for trace counts."""
    global _current  # ruff: ignore[global-statement]
    if _callbacks is None:
        yield None
        return
    previous = _current
    row = {"mode": mode, "archetype": archetype, "callback": name, "stages": {}, "trace": {}, "ir": {}}
    _current = row
    try:
        yield row["trace"]
        row["total_ns"] = sum(row["stages"].values())
        _callbacks.append(row)
    finally:
        _current = previous


def now_ns() -> int:
    """Monotonic wall-clock timestamp in nanoseconds."""
    return perf_counter_ns()


def record_visit(name: str, total_ns: int, own_ns: int) -> None:
    """Group completed visitor timings within a callback. These overlap the frontend stage."""
    if _current is None:
        return
    visits = _current.setdefault("visits", {})
    entry = visits.get(name)
    if entry is None:
        visits[name] = {"count": 1, "total_ns": total_ns, "own_ns": own_ns}
    else:
        entry["count"] += 1
        entry["total_ns"] += total_ns
        entry["own_ns"] += own_ns


def record(name: str, ns: int, arena=None, *, temp_slots: int | None = None) -> None:
    """Add a `ns`-nanosecond sample to stage `name`."""
    entry = _stages.get(name)
    if entry is None:
        _stages[name] = [ns, 1]
    else:
        entry[0] += ns
        entry[1] += 1
    if _current is not None:
        stages = _current["stages"]
        stages[name] = stages.get(name, 0) + ns
        if arena is not None:
            stats = arena.stats()
            if temp_slots is not None:
                stats["temp_slots"] = temp_slots
            _current["ir"][name] = stats


def snapshot() -> dict[str, dict[str, int]]:
    """Return each stage's total nanoseconds and sample count."""
    return {name: {"total_ns": total, "count": count} for name, (total, count) in _stages.items()}


def summary() -> dict:
    """Return stage totals, summed stage time and any requested callback details.

    Only completed callbacks have entries. If a caller catches a compilation error
    inside `collect()`, stage totals still include work recorded before the failure.
    """
    stages = snapshot()
    total_ns = sum(entry["total_ns"] for entry in stages.values())
    result = {"stages": stages, "total_ns": total_ns}
    if _callbacks is not None:
        result["callbacks"] = deepcopy(_callbacks)
    return result


def format_text() -> str:
    """Render a human-readable per-stage table sorted by total time (descending)."""
    stages = snapshot()
    if not stages:
        return "opt profile: no stages recorded"
    ordered = sorted(stages.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)
    total = sum(entry["total_ns"] for _, entry in ordered) or 1
    lines = ["opt profile (per compile stage):", f"  {'stage':<16}{'total':>10}{'share':>8}{'calls':>9}"]
    for name, entry in ordered:
        ms = entry["total_ns"] / 1_000_000
        share = 100 * entry["total_ns"] / total
        lines.append(f"  {name:<16}{ms:>8.1f}ms{share:>7.1f}%{entry['count']:>9}")
    return "\n".join(lines)
