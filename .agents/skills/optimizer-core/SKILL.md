---
name: optimizer-core
description: Read before editing anything under sonolus/backend/_opt (the Cython optimizer core), sonolus/backend/optimize, sonolus/backend/ops.py, or tools/gen_ops.py and tools/metrics.py. Covers the arena IR and its index-addressed invariants, what each optimization level runs, what the SONOLUS_OPT_DEBUG_BUILD build does and does not enable, the SONOLUS_OPT_TRACE and SONOLUS_OPT_PROFILE environment switches, what verify() checks and when it fires, running one named pass through debug_run, why the shim imports _opt lazily, regenerating the checked-in op tables, and the memory-management conventions in the nogil passes.
---

# The optimizer core

`sonolus/backend/_opt/` is the optimizer, written in Cython and compiled as C++. It publishes no docs, so its
docstrings and comments can be as internal as they need to be, and the `.pxd` files carry the load-bearing
contracts. Read the header docstring of the file you are changing first: `ir.pxd` has the IR design summary,
`midend.pyx` has the mid-end pass descriptions, `driver.pyx` has the pipeline, `kernels.pyx` has a contract block
you must read before touching a fold kernel.

## Shape of the thing

| File | Contents |
| --- | --- |
| `ir.pyx` / `ir.pxd` | The arena `Func`, marshal in and out, `verify()`, `debug_run` |
| `analysis.pyx` | Dominators, liveness, and the analyses the passes share |
| `midend.pyx` | `cfg_cleanup`, `build_ssa`, SCCP, GVN, DCE, LICM, `rewrite_switch`, `out_of_ssa` |
| `lower.pyx` | `lower_from_ssa`, if-conversion, temp allocation, RMW/Copy/store-result fusion |
| `kernels.pyx` | Constant-fold kernels: C-double evaluation of every foldable op |
| `emit.pyx` | `EngineNode` emission |
| `driver.pyx` | Level dispatch, the pipeline, the debug phase registry |
| `_ops_gen.pxd` / `_ops_gen.h` | Generated static op-metadata table (do not hand-edit) |
| `khash.h` / `_khash.pxd` | Vendored klib khash, used for the int-keyed hot maps |

`sonolus/backend/optimize/__init__.py` is a thin Python shim exposing `run_passes`, `optimize_and_finalize`,
`cfg_to_engine_node`, and the three level sentinels. It imports the compiled modules **inside** the functions, not
at module top: `_opt.ir` imports `optimize.flow`, so a top-level import would form a cycle. Keep it that way.

Everything in the arena is index-addressed: a value *is* an instruction and its value-id is its index into
`instrs`; a block, place, const, temp, and edge are likewise indices. There is no global mutable state, and the
`nogil` annotations document GIL-independence rather than actual threading: builds are serial.

## The levels

From `driver.pyx`'s `_pipeline`, which is the authoritative description:

- **minimal (-O0)**: `cfg_cleanup` -> bump allocation. If bump exceeds 4096 slots, first-fit packing reuses
  temporary storage and keeps all stores. If packing fails, a retry shortens array lifetimes at complete
  overwrites within a block. The mid-end is bypassed entirely.
- **fast (-O1)**: `cfg_cleanup` -> `build_ssa` -> `midend_round(allow_repeat=False)` -> `lower_from_ssa` ->
  try-bump allocation -> `fuse_rmw` -> `fuse_copy` -> `fuse_store_results`. No LICM, `rewrite_switch`, or
  if-conversion: iteration speed over codegen quality.
- **standard (-O2)**: `cfg_cleanup` -> `build_ssa` -> `midend_standard` -> `if_convert` -> `lower_from_ssa` ->
  packing allocation -> `fuse_rmw` -> `fuse_copy` -> `fuse_store_results`.

The allocation and fusion stages run only when allocation is requested. `fuse_copy` requires an allocated,
non-SSA arena: it combines contiguous static-address copies and zero stores using physical addresses. Zero stores
copy from the reserved ROM region defined by `ROM_ZERO_START` and `ROM_ZERO_COUNT` in `sonolus/backend/rom.py`.
Keep that region consistent with `ReadOnlyMemory` initialization in `script/internal/context.py`. Used store results,
source dependencies between stores, and possible aliasing between entity blocks and their array views constrain
which stores may fuse. `tests/backend/test_copy.py` pins these cases.

Standard packing also tries one layout that groups scalar copy partners, keeping array bases unchanged. It accepts
the candidate only when the combined self-copy, RMW, Copy, and store-result savings improve. An overflowing or tied
candidate falls back to first-fit. Fast's packing fallback does not try copy preferences. The scorer shares
`fuse_copy`'s run planner so its legality and cost decisions follow the same rules. Runs require at least two stores,
which may appear in any address order. Unordered lookahead has a per-block work budget, after which ascending runs
still fuse. Allocation tradeoffs and interference cases are pinned in `tests/backend/test_copy_allocation.py`.

Store-result fusion embeds a store in one read in the next statement or emitted branch test. Set variants and
Sonolus's `IncrementPost`/`DecrementPost` return the new value; `Pre` variants return the old value. Shared values,
conditional evaluation, intervening effects, and mutable address dependencies constrain reuse. Pointed addresses
also depend on implicit pointer-cell reads, so structural address equality alone does not justify forwarding.
`tests/backend/test_store_results.py` checks these cases, nested emission, and bounded chains.

The test oracle runs all three, so a pass that is only correct at one level fails `tests/script/` broadly rather
than in one place.

## Rebuilding and the debug build

A plain `uv sync` recompiles after a `.pyx`, `.pxd`, or `.h` edit: see the Checks section of `AGENTS.md`.

```
SONOLUS_OPT_DEBUG_BUILD=1 uv sync                     # bash: set for this command only
$env:SONOLUS_OPT_DEBUG_BUILD='1'; uv sync             # PowerShell: set for the whole session
$env:SONOLUS_OPT_DEBUG_BUILD=$null; uv sync           # PowerShell: back to release
```

What a debug build actually gives you is Cython's `boundscheck` and `wraparound`, so an out-of-range index inside a
pass traps instead of reading past an arena array. It also leaves `NDEBUG` undefined so C-level `assert()` fires,
but no `.pyx` source or vendored header currently uses one, so that half is dormant: bounds checking is the reason
to build debug today.

Every `.pyd` comes out 10 to 15 percent larger, which is the quick way to tell which build you have. The env var is
part of `[tool.uv] cache-keys`, so toggling it invalidates the cached extension by itself, and **unsetting it and
re-syncing is what gets you back to a release build**: leaving it set keeps you on the slower one silently.

`verify()` is *not* what the debug build buys you. Its checks are Python `assert` statements, which Cython compiles
to a runtime `__pyx_assertions_enabled()` test, so they fire in a release build too and go away only under
`python -O`. Build debug to catch out-of-range indexing inside a pass, not to turn `verify()` on.

`verify()` checks the arena invariants: block and arg slices in range, def-before-use in the linear stream,
dominance for SSA operands, phis only in SSA form, aux ranges per opcode, purity flags matching the static op
table, edge `src` consistency. It is wired into the debug entry points only: `debug_run`, the `run_*` phase
wrappers, and `analysis.pyx`'s `*_debug` helpers. The production pipeline never calls it, so a pass that corrupts
the arena surfaces as a wrong engine rather than as a failed assert.

## Watching a pass run

- `SONOLUS_OPT_TRACE=1` exports and prints the CFG after each pipeline stage, so you can watch the IR evolve.
- `SONOLUS_OPT_PROFILE=1` or `--profile` accumulates wall time per compilation stage. For callback timings,
  IR sizes and temporary slots, use `--profile-json PATH` or read `profiling.summary()` inside
  `with profiling.collect(callbacks=True):`.
- `SONOLUS_VISIT_STATS=1` enables the frontend's per-function visit statistics.
- `ir.debug_run(cfg, phases=[...])` marshals in, runs the named phases in order with a `verify()` between each,
  and exports back. `driver.pyx` registers `copy`, `cfg_cleanup`, `ssa`, `unssa`, `ifconv`, `lower`, `dominators`,
  `store_results` and the allocators `bump`, `packing`, `try_bump`, `minimal`. To reproduce -O0, use
  `phases=["cfg_cleanup", "minimal"]`. `midend.pyx` adds `sccp`, `gvn`, `dce`, `licm`, `rewrite_switch`, `midend`,
  and `midend_standard`. The registry is initialized regardless of import order. Check the
  `register_phase` calls in those files for the current names. To isolate copy fusion, use `phases=["bump", "copy"]`
  on a non-SSA CFG so allocation precedes fusion. `phases=["bump", "store_results"]` isolates store-result fusion.

## The op tables are generated

`sonolus/backend/ops.py` is the source of truth for the `Op` enum. `tools/gen_ops.py` reads it and regenerates two
checked-in files: `_ops_gen.pxd` (the `cdef` interface and a C enum giving every op a stable integer id in
declaration order, then the synthetic `OPX_*` opcodes) and `_ops_gen.h` (the actual `static const` arrays, which
are GIL-free to read from `nogil` code).

After adding or reordering an op:

```
python tools/gen_ops.py
uv sync
pytest tests/backend/test_ops_sync.py
```

`test_ops_sync.py` guards both directions: the checked-in sources against `ops.py`, and the *compiled* static
table against the enum. It keeps an independent copy of the expected foldable-op set so it cross-checks the
generator rather than merely re-running it.

Adding or reordering an op changes the emitted node trees, so expect it to invalidate goldens under
`tests/regressions/data/` and to move the metrics gate. Finish with the golden regeneration recipe and the gate,
both in the writing-tests skill.

## Fold kernels

`kernels.pyx` owns the numeric semantics SCCP folds with, and its rule is strict: each kernel is a **literal
transcription** of the oracle in `sonolus/backend/interpret.py` (and of `math_impls` for `Rem`/`Frac`, `easing.py`
for the 36 `Ease*`, `bucket.py` for `Judge`). For valid arities, `fold_op` returns `FOLD_NOT_CONSTANT` when the
oracle would raise or produce a complex result. `If` and `Switch*` also decline folding when the test or an examined
key fails `_f32_exact`, even if the oracle returns a real value. Otherwise the kernel reproduces the oracle's
double, including signed zero; the differential tests treat NaN bit patterns as equivalent.
`tests/backend/test_fold_kernels.py` checks this over Hypothesis-generated operands. Read the
contract block at the top of the file before touching a kernel, and see the runtime-semantics skill for the f32
guards.

## Node counts

`tools/metrics.py` compiles every `pydori` callback and reports per-callback node counts, per-op counts, and a
timing split. `tests/regressions/test_metrics_gate.py` gates the aggregate `effective_node_count` against a
committed baseline and hard-fails on a regression: run it after any change on a compiled hot path. The details are
in the writing-tests and runtime-semantics skills.

`tools/bench_compile.py` is the compile-time benchmark. It discards a warmup build, then reports min, median, and
the spread of the timed ones, so the noise floor sits next to the number: a difference smaller than the spread is
nothing. `--warmup` and `--repeat` control both.

Operation counts settle what the stopwatch cannot. Instrument the paths you touched, count how often each runs on
a full pydori build, and multiply by a microbenchmark of the added work. That is the only way to size a change
below the noise floor, and the only way to say anything at all about code this corpus never reaches: a guard for a
shape `pydori` does not contain executes zero times, so a green benchmark says nothing about its cost. Give the
bound for the case where it does run rather than implying the measurement covered it.

## Memory management

Prefer RAII over manual memory when the performance is comparable: `libcpp` containers or the vendored khash over
hand-rolled `malloc`/`free`, because the maintenance cost of manual lifetime management in a pass file this size is
real. khash is the established choice for the int-keyed hot maps (the const-intern map, for example) and is a
validated pattern here. The extension is built as C++, so `libcpp` containers are available too, though no current
map uses one.

Rework a buffer when you are already changing it. For a C++ operation that can allocate, check the exact
`libcpp` overload for `except +`. Cython then translates exceptions to Python errors, reacquiring the GIL on
the error path if needed. The caller must propagate the error. For example, `_Cleaner._copy_tail` uses
`except -1 nogil` around `vector::push_back`. Keep indices across vector growth since pointers can move.

khash bucket-iteration order is unspecified, so use a khash table for lookups only. Never produce output by
iterating one: collect into a vector and sort it. Byte-identical output is what the goldens and the metrics gate
compare, and hash order will not reproduce across runs. `_khash.pxd`'s module docstring carries the rest of the
contract: the iterator convention, the `ret` codes, and why the error-code API is what keeps the allocating paths
`noexcept`. Read it before adding a second table.
