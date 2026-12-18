import ast
from pathlib import Path


def test_text_files_use_utf8():
    root = Path(__file__).resolve().parents[1]
    missing = []
    for folder in ("emode", "packaging", "tests"):
        for path in (root / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    mode = node.args[1] if len(node.args) > 1 else None
                    if isinstance(mode, ast.Constant) and "b" in mode.value:
                        continue
                elif getattr(node.func, "attr", "") not in ("read_text", "write_text"):
                    continue
                if not any(
                    kw.arg == "encoding" and getattr(kw.value, "value", None) == "utf-8"
                    for kw in node.keywords
                ):
                    missing.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not missing, missing
