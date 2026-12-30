"""Every third-party package imported by ``dnanet`` must be declared in ``pyproject.toml``.

An undeclared import only works for as long as another dependency happens to pull the package in.
"""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path
from collections import defaultdict
from importlib.metadata import packages_distributions

import pytest
from packaging.utils import canonicalize_name
from packaging.requirements import Requirement


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / 'src' / 'dnanet'


def _is_type_checking(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test) in (
        'TYPE_CHECKING',
        'typing.TYPE_CHECKING',
    )


def _runtime_imports(node: ast.AST, lazy: bool = False):
    """Yield ``(top-level module, lazy)`` for absolute imports; lazy means inside a function.

    Imports under ``if TYPE_CHECKING:`` never run, so they need no installed package.
    """
    if isinstance(node, ast.Import):
        yield from ((alias.name.partition('.')[0], lazy) for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.level == 0:
        yield node.module.partition('.')[0], lazy

    if _is_type_checking(node):
        children = node.orelse
    else:
        children = ast.iter_child_nodes(node)
    lazy = lazy or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    for child in children:
        yield from _runtime_imports(child, lazy)


@pytest.fixture(scope='module')
def third_party_imports() -> dict[tuple[str, bool], set[str]]:
    """Map ``(module, lazy)`` to the source files that import it that way."""
    imports = defaultdict(set)
    for path in SOURCE.rglob('*.py'):
        for module, lazy in _runtime_imports(ast.parse(path.read_text(encoding='utf-8'))):
            if module != 'dnanet' and module not in sys.stdlib_module_names:
                imports[module, lazy].add(str(path.relative_to(ROOT)))
    return imports


@pytest.fixture(scope='module')
def project() -> dict:
    return tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']


def _names(requirements: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(requirement).name) for requirement in requirements}


def _undeclared(imports: dict[str, set[str]], declared: set[str]) -> dict[str, list[str]]:
    """Return the modules (with their importers) that no declared distribution provides."""
    providers = packages_distributions()  # e.g. {'sklearn': ['scikit-learn']}
    return {
        module: sorted(files)
        for module, files in imports.items()
        # A package that is not installed (optional group) is assumed to be named after its module.
        if declared.isdisjoint(map(canonicalize_name, providers.get(module, [module])))
    }


def test_scan_finds_known_imports(third_party_imports):
    """Guard the scan itself: a renamed distribution and a lazily imported optional one."""
    assert ('sklearn', False) in third_party_imports
    assert ('huggingface_hub', True) in third_party_imports


def test_module_level_imports_are_main_dependencies(third_party_imports, project):
    """These run on ``import dnanet...``, so an optional group is not enough."""
    imports = {module: files for (module, lazy), files in third_party_imports.items() if not lazy}
    assert _undeclared(imports, _names(project['dependencies'])) == {}


def test_lazy_imports_are_main_or_optional_dependencies(third_party_imports, project):
    imports = {module: files for (module, lazy), files in third_party_imports.items() if lazy}
    declared = _names(project['dependencies']).union(
        *map(_names, project['optional-dependencies'].values())
    )
    assert _undeclared(imports, declared) == {}
