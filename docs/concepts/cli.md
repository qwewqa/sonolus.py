# Command Line
The `sonolus-py` command line tool builds, serves, and validates a Sonolus.py project.

## The project module

When a command is run, the current directory is scanned for a single `*/project.py` or `*/__init__.py` to use as
the project module.

It's also possible to provide an explicit `module` argument giving the dotted path to the [project's](project.md)
package or module, e.g. `sonolus-py build my_engine`.

## `sonolus-py build`
Compiles the project and writes the engine and level packages to disk.

```bash
sonolus-py build [module] [--build-dir DIR]
```

- `--build-dir DIR`: directory to write output to. Defaults to `./build`.

## `sonolus-py dev`
Builds the project once, then serves it over HTTP and starts an interactive CLI for the server.

```bash
sonolus-py dev [module] [--build-dir DIR] [--port PORT]
```

- `--build-dir DIR`: defaults to `./build`.
- `--port PORT`: defaults to `8000`.

## `sonolus-py check`
Validates the project without writing engine or level output.

```bash
sonolus-py check [module]
```

`check` accepts the [shared options](#shared-options) below, except `--build-dir`.

## `sonolus-py schema`
Prints the project's archetype schema as JSON to stdout.

```bash
sonolus-py schema [module]
```

## Shared options
`build`, `dev`, and `check` all accept the following:

| Option | Default | Effect |
|---|---|---|
| `-O0`, `--optimize-minimal` | | Use the minimal optimization passes. |
| `-O1`, `--optimize-fast` | | Use the fast optimization passes. |
| `-O2`, `--optimize-standard` | used if none of `-O0`/`-O1`/`-O2` is given | Use the standard optimization passes. |
| `--runtime-checks MODE` | build/check: none; dev: notify | none: off; terminate: stop; notify: log/pause/stop. |
| `--gc` | off | Enable the Python garbage collector during compilation. |
| `--no-gc` | on | Disable the Python garbage collector during compilation. |
| `--play`/`--watch`/`--preview`/`--tutorial` | all by default | Restrict built/checked components to those given. |
| `-v`, `--verbose` | off | Print full compilation tracebacks. |
| `--profile` | off | Print a per-stage compile timing summary to stderr. Not available for `dev`. |
| `--profile-json PATH` | | Write stage and callback profiles as JSON and print the summary. Unavailable for `dev`. |

`check` takes the `-O` options for compatibility with `build` and `dev`, but ignores them.

For debugging, `-O0` skips dead-store elimination and the main optimization passes. If a callback needs
more than 4096 temporary slots, the compiler tries to reuse slots after their last use. A callback can still
exceed the limit. Try `-O1` if that happens or if the unoptimized engine runs too slowly.

## Finding slow callbacks

Run `sonolus-py build --profile-json profile.json`, then sort the callbacks by time.

```python
import json
from pathlib import Path

profile = json.loads(Path("profile.json").read_text(encoding="utf-8"))
for row in sorted(profile["callbacks"], key=lambda item: item["total_ns"], reverse=True)[:10]:
    name = ".".join(filter(None, [row["mode"], row["archetype"], row["callback"]]))
    print(name, round(row["total_ns"] / 1e6, 1), "ms", row["trace"]["statements"], "statements")
```

Each entry covers one compiled callback. Derived archetypes share the entry for their base archetype.
Global callbacks have a null `archetype`. The `stages` values in each entry are nanoseconds and `total_ns`
is their sum. Importing the project, registering nodes and packaging the engine take additional time.

Use `trace` to see how many blocks, edges and statements the frontend reached. Even a build with
`--play` can include callbacks from the default Watch and Tutorial implementations.
`check --profile-json` only traces callbacks, so its `ir` entries are empty.

Compare the intermediate representation in `ir` across stages to see where a callback grows.

- `instrs` counts all instructions in the arena, including operands and any instructions left unused
  by a rewrite. `statement_roots` counts instructions marked as top-level statements.
- `buffer_bytes` measures the capacity of the arena's seven main buffers in bytes. It excludes other
  arenas, lookup tables, scratch space and Python objects.
- `allocate` includes the final instruction fusions at `-O1` and `-O2`. Its `temp_slots` field gives the
  number of slots from zero through the highest slot reserved. Gaps and unused array elements count.

Runtime cost depends on which paths the engine executes.

To find helpers the compiler traces repeatedly, set `SONOLUS_VISIT_STATS=1` before running `check`
or `build` with `--profile-json`. Callbacks with recorded frontend visits include a `visits` map keyed
by qualified name. The `count` includes completed traces of the callback and its helpers.
Calls to `@meta_fn` functions also count, even when they raise an exception that the caller
catches. A retry can count a helper twice, and functions with the same qualified name share
an entry. Use `own_ns` to exclude nested visits. The inclusive `total_ns` values overlap.
Leave these timers off when comparing build times.

## Programmatic usage
Most of the same functionality is available as methods on [`Project`][sonolus.script.project.Project]:
[`Project.build`][sonolus.script.project.Project.build], [`Project.dev`][sonolus.script.project.Project.dev], and
[`Project.schema`][sonolus.script.project.Project.schema].
