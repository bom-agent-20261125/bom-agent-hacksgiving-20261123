"""Pre-flight environment / import-layout check for APMCM 2026 Problem C.

Self-contained by design: standard library ONLY, no project imports. It runs
from any working directory -- including a lone copy dropped on the Desktop --
and never imports ``config`` or ``q1_classify``, so it can diagnose a broken
layout instead of crashing on it.

Usage::

    python code/env_check.py                       # check this project
    python code/env_check.py --file path/to.py    # explain that file's imports

The modelling thresholds still live exclusively in config.yaml. The small
constants below are only bootstrap hints for the diagnostic tool itself; when
a project root is found, the package list is read from requirements.txt.

Exits 0 when the layout is usable, 1 when anything is broken.
"""

from __future__ import annotations

import ast
import importlib.metadata as metadata
import sys
from pathlib import Path

ANCHOR = "config.yaml"
MAX_UP = 6
FALLBACK_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML",
)
LAYOUT_FILES = (
    "config.yaml",
    "config.py",
    "plot_utils.py",
    "registry.py",
    "code/q1_classify.py",
    "code/q1_verify.py",
    "data/Data01_AfricanPenguins_seasurface_calls_acoustics.csv",
    "figures/fig_q1_cm.png",
    "figures/fig_q1_cm.pdf",
    "tables/tab_q1_metrics.csv",
    "tables/tab_q1_feature_importance.csv",
    "tables/tab_q1_nonparametric.csv",
    "tables/tab_q1_descriptive.csv",
)
STDLIB_HINT = {
    "__future__", "ast", "importlib", "itertools", "math", "pathlib", "re",
    "struct", "sys", "types", "os", "json", "csv", "collections", "hashlib",
    "base64", "urllib", "time", "subprocess", "typing", "dataclasses",
}


class Board:
    """Collect and render PASS / FAIL / INFO lines."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, bool | None, str]] = []

    def add(self, label: str, ok: bool | None, detail: str = "") -> None:
        """Append one row. ``ok=None`` renders as an informational line."""
        self.rows.append((label, ok, detail))

    def render(self) -> int:
        """Print the board and return the process exit code."""
        print("=== environment / layout check ===")
        failed = 0
        for label, ok, detail in self.rows:
            tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
            if ok is False:
                failed += 1
            line = f"[{tag}] {label}"
            if detail:
                line += f"  -- {detail}"
            print(line)
        print("-" * 40)
        print(f"{failed} problem(s)" if failed else "layout OK")
        return 1 if failed else 0


def find_root(start: Path) -> Path | None:
    """Walk upwards looking for config.yaml, the project anchor.

    Args:
        start: A file or directory to start from.

    Returns:
        The first ancestor containing ``config.yaml``, or ``None``.
    """
    base = start if start.is_dir() else start.parent
    for candidate in [base, *base.parents][:MAX_UP]:
        if (candidate / ANCHOR).is_file():
            return candidate
    return None


def packages_from(root: Path | None) -> tuple[str, ...]:
    """Read package names from requirements.txt when available.

    Args:
        root: Project root, or ``None`` when the layout is broken.

    Returns:
        Package names without version specifiers.
    """
    if root is None:
        return FALLBACK_PACKAGES
    req = root / "requirements.txt"
    if not req.is_file():
        return FALLBACK_PACKAGES
    names: list[str] = []
    for raw in req.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        for sep in ("==", ">=", "<=", "~=", ">", "<", "!=", "["):
            line = line.split(sep, 1)[0]
        names.append(line.strip())
    return tuple(n for n in dict.fromkeys(names) if n) or FALLBACK_PACKAGES


def _norm(name: str) -> str:
    """Normalise a distribution / module name for comparison."""
    return name.lower().replace("_", "-").replace(".", "-")


def third_party_tops(packages: tuple[str, ...]) -> set[str]:
    """Top-level module names exported by the required distributions.

    Uses installed distribution metadata rather than ``sys.path`` -- the
    checker itself lives in ``code/``, and consulting ``sys.path`` would make
    a Desktop file appear to resolve ``q1_classify`` when it cannot.

    Args:
        packages: Distribution names from requirements.txt (or the fallback).

    Returns:
        Set of importable top-level names owned by those distributions.
    """
    allowed = {_norm(p) for p in packages}
    tops: set[str] = set()
    try:
        mapping = metadata.packages_distributions()
    except Exception:
        return tops
    for top, dists in mapping.items():
        if any(_norm(d) in allowed for d in dists):
            tops.add(top)
    return tops


def module_resolvable(name: str, search_dirs: tuple[Path, ...],
                      third_party: set[str]) -> str:
    """Explain where a top-level module resolves from.

    Args:
        name: Module name as written in the import statement.
        search_dirs: Directories the target script can actually see.
        third_party: Top-level names provided by installed dependencies.

    Returns:
        A short human-readable reason, or ``""`` when it resolves fine.
    """
    top = name.split(".", 1)[0]
    if top in STDLIB_HINT:
        return ""
    for d in search_dirs:
        if (d / f"{top}.py").is_file() or (d / top / "__init__.py").is_file():
            return ""
    if top in third_party:
        return ""
    return f"cannot resolve '{name}'"


def imports_of(path: Path) -> list[tuple[int, str]]:
    """Statically collect top-level imports with their line numbers.

    Args:
        path: Python source file.

    Returns:
        ``(line_number, module_name)`` pairs in source order.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return sorted(set(found))


def check_layout(board: Board, root: Path | None) -> None:
    """Record interpreter, dependency and project-file checks."""
    board.add("python executable", None, sys.executable)
    board.add("python version", None, sys.version.split()[0])
    board.add("working directory", None, str(Path.cwd()))
    board.add("this script", None, str(Path(__file__).resolve()))

    if root is None:
        board.add("project root (config.yaml)", False,
                  "not found within the parent chain")
    else:
        board.add("project root (config.yaml)", True, str(root))
        missing = [rel for rel in LAYOUT_FILES if not (root / rel).exists()]
        board.add("required project files", not missing,
                  f"missing: {missing}" if missing else f"{len(LAYOUT_FILES)} present")

    for pkg in packages_from(root):
        try:
            ver = metadata.version(pkg)
            board.add(f"package {pkg}", True, ver)
        except metadata.PackageNotFoundError:
            board.add(f"package {pkg}", False, "not installed")


def check_file(board: Board, target: Path, root: Path | None) -> None:
    """Diagnose every import in ``target`` against the real search path."""
    board.add("target file", None, str(target.resolve()))
    board.add("target project root (config.yaml)", root is not None,
              str(root) if root else "none -- this file is outside the project")
    if not target.is_file():
        board.add("target file exists", False, "not found")
        return
    # Mirror the target's real runtime search path: its own directory plus
    # its own project root (if it has one). Do NOT borrow this checker's root
    # or the cwd -- a lone file on the Desktop sees neither of those.
    dirs_list = [target.parent]
    if root is not None:
        dirs_list.append(root)
    dirs = tuple(dict.fromkeys(dirs_list))
    try:
        collected = imports_of(target)
    except (SyntaxError, UnicodeDecodeError) as exc:
        board.add("target parses", False, repr(exc))
        return

    checker_root = find_root(Path(__file__).resolve())
    third_party = third_party_tops(packages_from(checker_root))
    unresolved: list[tuple[int, str]] = []
    for lineno, name in collected:
        reason = module_resolvable(name, dirs, third_party)
        if reason:
            unresolved.append((lineno, name))
    board.add(f"{len(collected)} imports parsed", True, "")
    for lineno, name in unresolved:
        board.add(f"line {lineno}: import {name}", False,
                  "no local module and no installed package")
    if unresolved:
        board.add("likely cause", None,
                  "script sits outside the project folder; its sibling modules are missing")
        board.add("fix 1", None,
                  "VS Code: File > Open Folder on the project root, not a lone .py")
        board.add("fix 2", None,
                  "copy the WHOLE project folder; a single .py cannot stand alone")
        board.add("fix 3", None,
                  "run: python <project>/code/q1_verify.py  (cwd can be anywhere)")
        board.add("editor note", None,
                  "'Connection to server got closed' = Pylance crashed; "
                  "Ctrl+Shift+P > Python: Restart Language Server")
    else:
        board.add("all imports resolvable", True, "")


def main(argv: list[str]) -> int:
    """Entry point."""
    board = Board()
    script = Path(__file__).resolve()
    root = find_root(script)

    target: Path | None = None
    if "--file" in argv:
        idx = argv.index("--file")
        if idx + 1 < len(argv):
            target = Path(argv[idx + 1]).resolve()
        else:
            print("--file needs a path")
            return 1

    check_layout(board, root)
    if target is not None:
        # A lone file on the Desktop has no project root of its own -- and
        # that is exactly what must be reported.
        check_file(board, target, find_root(target))
    elif root is None:
        board.add("layout hint", None,
                  "pass --file <script.py> to diagnose a specific file's imports")
    return board.render()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
