"""
The package is layered: a module may import only from its own layer or from the
layers it is allowed to depend on.

    utils                          nothing in uncprop
    methods.probability            utils
    methods.emulator               methods.probability, utils
    methods.inference              methods.probability, utils
    methods.surrogate              methods.emulator, methods.inference, methods.probability, utils
    methods.surrogate_inference    every methods layer, utils
    problems                       methods, utils

Every import statement in uncprop is checked, including imports inside functions.
"""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'uncprop'

ALLOWED = {
    'utils': set(),
    'methods.probability': {'utils'},
    'methods.emulator': {'methods.probability', 'utils'},
    'methods.inference': {'methods.probability', 'utils'},
    'methods.surrogate': {'methods.emulator', 'methods.inference', 'methods.probability', 'utils'},
    'methods.surrogate_inference': {'methods.surrogate', 'methods.emulator', 'methods.inference',
                                    'methods.probability', 'utils'},
    'problems': {'methods.surrogate_inference', 'methods.surrogate', 'methods.emulator',
                 'methods.inference', 'methods.probability', 'utils'},
}


def layer(module: str) -> str | None:
    """The layer of a dotted module name inside uncprop, e.g. 'methods.emulator'."""
    parts = module.split('.')
    if parts[0] != 'uncprop' or len(parts) < 2:
        return None
    key = '.'.join(parts[1:3]) if parts[1] == 'methods' else parts[1]
    return key if key in ALLOWED else None


def imported_modules(path: Path) -> list[str]:
    modules = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.append(node.module)
            modules += [f'{node.module}.{alias.name}' for alias in node.names]
    return modules


def test_every_module_has_a_layer():
    for path in PACKAGE.rglob('*.py'):
        module = '.'.join(path.relative_to(PACKAGE.parent).with_suffix('').parts)
        if path.name == '__init__.py' and path.parent in (PACKAGE, PACKAGE / 'methods'):
            continue
        assert layer(module) is not None, f'{module} is in no layer'


def test_imports_respect_layers():
    violations = []
    for path in PACKAGE.rglob('*.py'):
        own = layer('.'.join(path.relative_to(PACKAGE.parent).with_suffix('').parts))
        for imported in imported_modules(path):
            target = layer(imported)
            if target is not None and target != own and target not in ALLOWED.get(own, set()):
                violations.append(f'{path.relative_to(PACKAGE.parent)} ({own}) imports {imported} ({target})')
    assert not violations, '\n'.join(sorted(set(violations)))
