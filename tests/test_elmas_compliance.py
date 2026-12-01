"""Automated ELMAS.md AST compliance, DAG, naming, and secret-hygiene tests."""

from __future__ import annotations

import ast
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"

BANNED_NAMES = frozenset({"utils", "helpers", "misc", "common", "temp", "final", "v2"})
ALLOWED_DAG_DEPS: dict[str, set[str]] = {
    "core": set(),
    "ingestion": {"core"},
    "features": {"core"},
    "modeling": {"core", "features"},
    "evaluation": {"core", "features", "modeling"},
    "visualization": {"core", "evaluation", "modeling"},
}
COMPOUND_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)
VALID_PREFIXES = ("is_", "has_", "can_")
SECRET_PATTERN = re.compile(r"(ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|KAGGLE_KEY\s*=\s*['\"][A-Za-z0-9]+)")


def _max_block_depth(node: ast.AST, depth: int = 0) -> int:
    """Compute strict maximum nested compound-statement depth including elif."""
    best = depth
    for child in ast.iter_child_nodes(node):
        next_depth = depth + 1 if isinstance(child, COMPOUND_NODES) else depth
        best = max(best, _max_block_depth(child, next_depth))
    return best


def test_no_banned_catchall_paths() -> None:
    """Reject ELMAS.md banned catch-all directory or module names."""
    for path in SRC_ROOT.rglob("*"):
        if any(part in BANNED_NAMES for part in path.parts) or path.stem in BANNED_NAMES:
            raise AssertionError(f"Banned ELMAS.md catch-all path: {path}")


def test_file_line_param_and_strict_nesting_limits() -> None:
    """Enforce <=350 lines, <=3 params, and <=3 strict block depth across src and main.py."""
    py_files = sorted(SRC_ROOT.rglob("*.py")) + [PROJECT_ROOT / "main.py"]
    assert len(py_files) >= 12
    for py_path in py_files:
        text = py_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 350, f"{py_path} exceeds 350 lines ({len(lines)})"
        assert not SECRET_PATTERN.search(text), f"Potential hardcoded secret in {py_path}"

        tree = ast.parse(text, filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            n_params = len(node.args.posonlyargs) + len(node.args.args) + len(node.args.kwonlyargs)
            assert n_params <= 3, f"{py_path.name}:{node.name} has {n_params} params (>3)"
            depth = _max_block_depth(node)
            assert depth <= 3, f"{py_path.name}:{node.name} has strict nesting depth {depth} (>3)"


def test_unidirectional_domain_dependency_dag() -> None:
    """Enforce strict unidirectional DAG imports across all six src layers."""
    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        rel_parts = py_path.relative_to(SRC_ROOT).parts
        if len(rel_parts) < 2:
            continue
        pkg = rel_parts[0]
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
                target = node.module.split(".")[1]
                if target != pkg:
                    assert target in ALLOWED_DAG_DEPS[pkg], (
                        f"DAG violation: {pkg} imports {target} in {py_path.name}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("src."):
                        target = alias.name.split(".")[1]
                        if target != pkg:
                            assert target in ALLOWED_DAG_DEPS[pkg], (
                                f"DAG violation: {pkg} imports {target} in {py_path.name}"
                            )


def test_exported_functions_docstrings_and_naming() -> None:
    """Require docstrings and verb_noun or boolean-prefix naming on exported functions."""
    for py_path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            assert ast.get_docstring(node), f"Missing docstring on {py_path.name}:{node.name}"
            has_verb = "_" in node.name or node.name.startswith(VALID_PREFIXES)
            assert has_verb, f"Non-descriptive exported function name {py_path.name}:{node.name}"
