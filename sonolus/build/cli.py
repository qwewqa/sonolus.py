import argparse
import gc
import importlib
import json
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import ModuleType

from sonolus.backend.excepthook import print_simple_traceback, should_filter_traceback
from sonolus.backend.optimize import FAST_PASSES, MINIMAL_PASSES, STANDARD_PASSES, profiling
from sonolus.build.collection import Collection, validate_item_name
from sonolus.build.dev_server import build_site, serve_site
from sonolus.build.engine import package_engine, validate_engine
from sonolus.build.level import package_level_data
from sonolus.build.project import build_project_to_collection, get_project_schema
from sonolus.script.internal.context import ProjectContextState, RuntimeChecks
from sonolus.script.internal.error import CompilationError
from sonolus.script.project import BuildConfig, Project


def find_default_module() -> str | None:
    current_dir = Path.cwd()

    potential_modules = []

    project_files = list(current_dir.glob("*/project.py"))
    potential_modules.extend(str(f.parent.relative_to(current_dir)).replace("/", ".") for f in project_files)

    init_files = list(current_dir.glob("*/__init__.py"))
    potential_modules.extend(str(f.parent.relative_to(current_dir)).replace("/", ".") for f in init_files)

    potential_modules = [m for m in set(potential_modules) if m]

    return potential_modules[0] if len(potential_modules) == 1 else None


def _is_missing_module_prefix(error: ModuleNotFoundError, module_path: str) -> bool:
    """Return whether an import failed because a requested module prefix is absent."""
    if error.name is None:
        return False
    return module_path.split(".")[: len(error.name.split("."))] == error.name.split(".")


def import_project(module_path: str) -> tuple[Project, ModuleType, set[str]] | tuple[None, None, None]:
    try:
        initial_modules = set(sys.modules)

        current_dir = str(Path.cwd())
        if current_dir not in sys.path:
            sys.path.insert(0, current_dir)

        project = None

        try:
            project_module = importlib.import_module(module_path)
            project = getattr(project_module, "project", None)
        except ModuleNotFoundError as e:
            if not _is_missing_module_prefix(e, module_path):
                raise

        if project is None:
            try:
                project_module = importlib.import_module(f"{module_path}.project")
                project = getattr(project_module, "project", None)
            except ModuleNotFoundError as e:
                if not _is_missing_module_prefix(e, f"{module_path}.project"):
                    raise

        if project is None:
            print(f"Error: No Project instance found in module {module_path} or {module_path}.project")
            return None, None, None
        if not isinstance(project, Project):
            raise TypeError(
                f"Expected project in module {project_module.__name__} to be a Project instance, "
                f"got {type(project).__name__}"
            )

        return project, project_module, initial_modules
    except Exception as e:
        print(f"Error: Failed to import project: {e}")
        raise e from None


def build_project(project: Project, build_dir: Path, config: BuildConfig):
    validate_item_name(project.engine.name, "Engine name")
    for level in project.levels:
        validate_item_name(level.name, "Level name")

    dist_dir = build_dir / "dist"
    levels_dir = dist_dir / "levels"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)
    levels_dir.mkdir(parents=True, exist_ok=True)

    package_engine(project.engine.data, config).write(dist_dir / "engine")

    for level in project.levels:
        level_path = levels_dir / level.name
        level_path.write_bytes(package_level_data(level.data))


def validate_project(project: Project, config: BuildConfig):
    validate_engine(project.engine.data, config)


def build_collection(
    project: Project,
    build_dir: Path,
    config: BuildConfig | None,
    project_state: ProjectContextState | None = None,
) -> Collection:
    collection = build_project_to_collection(project, config, project_state=project_state)

    write_collection(collection, build_dir)

    return collection


def write_collection(collection: Collection, build_dir: Path, *, clear: bool = True):
    site_dir = build_dir / "site"
    if clear and site_dir.exists():
        shutil.rmtree(site_dir)
    site_dir.mkdir(parents=True, exist_ok=True)

    collection.write(site_dir)


def get_config(args: argparse.Namespace) -> BuildConfig:
    if hasattr(args, "optimize_minimal") and args.optimize_minimal:
        optimization_passes = MINIMAL_PASSES
    elif hasattr(args, "optimize_fast") and args.optimize_fast:
        optimization_passes = FAST_PASSES
    elif hasattr(args, "optimize_standard") and args.optimize_standard:
        optimization_passes = STANDARD_PASSES
    else:
        optimization_passes = STANDARD_PASSES

    if any(hasattr(args, attr) and getattr(args, attr) for attr in ["play", "watch", "preview", "tutorial"]):
        build_play = hasattr(args, "play") and args.play
        build_watch = hasattr(args, "watch") and args.watch
        build_preview = hasattr(args, "preview") and args.preview
        build_tutorial = hasattr(args, "tutorial") and args.tutorial
    else:
        build_play = build_watch = build_preview = build_tutorial = True

    return BuildConfig(
        passes=optimization_passes,
        build_play=build_play,
        build_watch=build_watch,
        build_preview=build_preview,
        build_tutorial=build_tutorial,
        runtime_checks=get_runtime_checks(args),
        verbose=hasattr(args, "verbose") and args.verbose,
    )


def get_runtime_checks(args: argparse.Namespace) -> RuntimeChecks:
    if hasattr(args, "runtime_checks") and args.runtime_checks:
        return {
            "none": RuntimeChecks.NONE,
            "terminate": RuntimeChecks.TERMINATE,
            "notify": RuntimeChecks.NOTIFY_AND_TERMINATE,
        }[args.runtime_checks]
    return RuntimeChecks.NOTIFY_AND_TERMINATE if args.command == "dev" else RuntimeChecks.NONE


def emit_profile(args: argparse.Namespace) -> None:
    """Print / write the accumulated compile profile if profiling is enabled."""
    if profiling.enabled:
        print(profiling.format_text(), file=sys.stderr)
    json_path = getattr(args, "profile_json", None)
    if json_path:
        Path(json_path).write_text(json.dumps(profiling.summary(), indent=2), encoding="utf-8")
        print(f"Wrote compile profile to {json_path}", file=sys.stderr)


def _build_or_check(project: Project, args: argparse.Namespace) -> None:
    # Scope collection to this command so later builds cannot retain callback details.
    requested = args.profile or args.profile_json or profiling.enabled
    with profiling.collect(callbacks=bool(args.profile_json)) if requested else nullcontext():
        start_time = perf_counter()
        config = get_config(args)
        if args.command == "build":
            build_dir = Path(args.build_dir)
            build_project(project, build_dir, config)
            elapsed = perf_counter() - start_time
            print(f"Project built successfully to '{build_dir.resolve()}' in {elapsed:.2f}s")
        else:
            validate_project(project, config)
            elapsed = perf_counter() - start_time
            print(f"Project validation completed successfully in {elapsed:.2f}s")
        emit_profile(args)


def main():
    sys.setrecursionlimit(10_000)

    parser = argparse.ArgumentParser(description="Sonolus project build and development tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_arguments(parser, *, optimization_note: str | None = None):
        optimization_owner = (
            parser.add_argument_group("optimization", optimization_note) if optimization_note else parser
        )
        optimization_group = optimization_owner.add_mutually_exclusive_group()
        optimization_group.add_argument(
            "-O0", "--optimize-minimal", action="store_true", help="Use minimal optimization passes"
        )
        optimization_group.add_argument(
            "-O1", "--optimize-fast", action="store_true", help="Use fast optimization passes"
        )
        optimization_group.add_argument(
            "-O2", "--optimize-standard", action="store_true", help="Use standard optimization passes"
        )

        parser.add_argument(
            "--runtime-checks",
            choices=["none", "terminate", "notify"],
            help="Runtime error checking mode (default: none for build, notify for dev)",
        )

        gc_group = parser.add_mutually_exclusive_group()
        gc_group.add_argument("--no-gc", action="store_true", default=True, help="Disable garbage collection (default)")
        gc_group.add_argument("--gc", action="store_true", help="Enable garbage collection")

        build_components = parser.add_argument_group(
            "build components", "If none of these are given, all four components are built."
        )
        build_components.add_argument("--play", action="store_true", help="Build play component")
        build_components.add_argument("--watch", action="store_true", help="Build watch component")
        build_components.add_argument("--preview", action="store_true", help="Build preview component")
        build_components.add_argument("--tutorial", action="store_true", help="Build tutorial component")

        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help=(
                "Print the full traceback for a compilation error instead of a simplified summary when one is available"
            ),
        )

        profile_group = parser.add_argument_group("compile profiling")
        profile_group.add_argument(
            "--profile", action="store_true", help="Print a per-stage compile timing summary to stderr"
        )
        profile_group.add_argument(
            "--profile-json", metavar="PATH", help="Write stage timings and per-callback graph sizes as JSON to PATH"
        )

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument(
        "module",
        type=str,
        nargs="?",
        help="Module path (e.g., 'module.name'). If omitted, will auto-detect if only one module exists.",
    )
    build_parser.add_argument(
        "--build-dir", type=str, default="./build", help="Directory to write the built engine to (default: ./build)"
    )
    add_common_arguments(build_parser)

    dev_parser = subparsers.add_parser("dev")
    dev_parser.add_argument(
        "module",
        type=str,
        nargs="?",
        help="Module path (e.g., 'module.name'). If omitted, will auto-detect if only one module exists.",
    )
    dev_parser.add_argument(
        "--build-dir",
        type=str,
        default="./build",
        help="Directory to build into and serve from (default: ./build)",
    )
    dev_parser.add_argument(
        "--port", type=int, default=8000, help="Port to serve the development server on (default: 8000)"
    )
    add_common_arguments(dev_parser)

    schema_parser = subparsers.add_parser("schema")
    schema_parser.add_argument(
        "module",
        type=str,
        nargs="?",
        help="Module path (e.g., 'module.name'). If omitted, will auto-detect if only one module exists.",
    )

    check_parser = subparsers.add_parser("check")
    check_parser.add_argument(
        "module",
        type=str,
        nargs="?",
        help="Module path (e.g., 'module.name'). If omitted, will auto-detect if only one module exists.",
    )
    add_common_arguments(
        check_parser,
        optimization_note="Accepted for compatibility with build and dev: check does not optimize, "
        "so these have no effect.",
    )

    args = parser.parse_args()

    if args.command == "dev" and (getattr(args, "profile", False) or getattr(args, "profile_json", None)):
        parser.error("--profile/--profile-json are not supported for 'dev'; use 'build' or 'check' instead")

    if not args.module:
        default_module = find_default_module()
        if default_module:
            if args.command != "schema":
                print(f"Using auto-detected module: {default_module}")
            args.module = default_module
        else:
            parser.error("Module argument is required when multiple or no modules are found")

    if args.command in {"build", "check", "dev"}:
        if hasattr(args, "gc") and args.gc:
            gc.enable()
        elif hasattr(args, "no_gc") and args.no_gc:
            gc.disable()

    start_time = perf_counter()
    project, project_module, core_module_names = import_project(args.module)
    end_time = perf_counter()
    if project is None:
        sys.exit(1)
    print(f"Project imported in {end_time - start_time:.2f}s", file=sys.stderr)

    try:
        if args.command in {"build", "check"}:
            _build_or_check(project, args)
        elif args.command == "dev":
            build_dir = Path(args.build_dir)
            config = get_config(args)
            server_state = build_site(project, build_dir, config, project_module.__name__, core_module_names)
            # Let a successful rebuild release the first project and its module.
            del project, project_module
            serve_site(build_dir / "site", args.port, server_state)
        elif args.command == "schema":
            print(json.dumps(get_project_schema(project), indent=2))
    except CompilationError:
        if args.verbose:
            raise
        exc_info = sys.exc_info()
        print_simple_traceback(*exc_info)
        # An error with no compiled-code frame, such as an optimizer failure, prints in full either way, so
        # the hint would promise details -v does not have.
        if should_filter_traceback(exc_info[2]):
            print("\nFor more details, run with the --verbose (-v) flag.")
        sys.exit(1)
