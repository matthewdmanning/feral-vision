"""Enforce documented repository boundary and convention rules."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_ROOT = ROOT / "src" / "sightkit_learn"
TERRAFORM_TEST_ROOTS = (
    ROOT / "feral-vision" / "terraform" / "tests",
    ROOT / "src" / "templates" / "terraform" / "tests",
)
FORBIDDEN_LIBRARY_IMPORTS = {"feral_vision", "scripts", "templates", "tests"}


def _imported_top_level_modules(path: Path) -> list[tuple[int, str]]:
    """Return ``(lineno, top_level_module)`` pairs imported in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.append((node.lineno, node.module.split(".")[0]))
    return imports


def test_library_does_not_import_project_code() -> None:
    """Keep ``src/sightkit_learn`` free of production and template imports."""
    violations: list[str] = []
    for path in sorted(LIBRARY_ROOT.rglob("*.py")):
        for lineno, module in _imported_top_level_modules(path):
            if module in FORBIDDEN_LIBRARY_IMPORTS:
                rel = path.relative_to(ROOT).as_posix()
                violations.append(f"{rel}:{lineno} imports forbidden module {module!r}")
    assert not violations, "\n".join(violations)


def test_terraform_tests_stay_in_dedicated_directory() -> None:
    """Keep all ``*.tftest.hcl`` files inside dedicated Terraform test directories."""
    violations = [
        path.relative_to(ROOT).as_posix()
        for path in sorted(ROOT.rglob("*.tftest.hcl"))
        if not any(path.is_relative_to(root) for root in TERRAFORM_TEST_ROOTS)
        and ".git" not in path.parts
        and ".venv" not in path.parts
    ]
    assert not violations, (
        "Terraform test files found outside dedicated Terraform test directories:\n"
        + "\n".join(violations)
    )
