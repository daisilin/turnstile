import ast
import inspect
from pathlib import Path

import turnstile


STUB_PATH = Path(__file__).resolve().parent.parent / "turnstile.pyi"


def _stub_classes() -> dict[str, ast.ClassDef]:
    tree = ast.parse(STUB_PATH.read_text())
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    }


def _stub_method_names(cls_node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for node in cls_node.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "__init__":
                continue
            names.add(node.name)
    return names


def _runtime_method_names(cls: type) -> set[str]:
    names: set[str] = set()
    for name, _ in inspect.getmembers(cls):
        if name.startswith("_") and name not in ("__enter__", "__exit__"):
            continue
        names.add(name)
    return names


def test_proxy_stub_matches_runtime():
    stub_classes = _stub_classes()
    assert "Proxy" in stub_classes, "Proxy missing from stub"

    stub_methods = _stub_method_names(stub_classes["Proxy"])
    runtime_methods = _runtime_method_names(turnstile.Proxy)

    missing_from_runtime = stub_methods - runtime_methods
    assert not missing_from_runtime, (
        f"Stub declares methods not found at runtime: {missing_from_runtime}"
    )


def test_training_sequence_stub_matches_runtime():
    stub_classes = _stub_classes()
    assert "TrainingSequence" in stub_classes, "TrainingSequence missing from stub"

    stub_methods = _stub_method_names(stub_classes["TrainingSequence"])
    runtime_methods = _runtime_method_names(turnstile.TrainingSequence)

    missing_from_runtime = stub_methods - runtime_methods
    assert not missing_from_runtime, (
        f"Stub declares methods not found at runtime: {missing_from_runtime}"
    )
