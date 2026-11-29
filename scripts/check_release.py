"""Validate source syntax, hashes, and release contents without running research code."""

import ast
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SOURCE_MANIFEST.json"
ALLOWED_SUFFIXES = {".py", ".md", ".json", ".txt", ".yml"}
EXTERNAL_MODULES = {
    "numpy", "torch", "torchvision", "timm", "PIL", "safetensors",
    "pyarrow", "huggingface_hub", "faiss",
}
SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"),
)


def validate():
    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    records = manifest["files"]
    expected = {row["path"]: row for row in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate manifest path")
    for name in expected:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
            raise ValueError(f"Unsafe manifest path: {name}")
    actual = {
        path.relative_to(ROOT).as_posix(): path
        for path in ROOT.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(ROOT).parts
    }
    if set(actual) != set(expected) | {MANIFEST}:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected) - {MANIFEST})
        raise ValueError(f"Release inventory mismatch: missing={missing}, extra={extra}")

    local_modules = {p.stem for p in (ROOT / "code").glob("*.py")}
    parsed = 0
    for name, path in sorted(actual.items()):
        if path.is_symlink():
            raise ValueError(f"Symlinks are excluded: {name}")
        if path.suffix not in ALLOWED_SUFFIXES and name != ".gitignore":
            raise ValueError(f"Disallowed release file: {name}")
        data = path.read_bytes()
        if len(data) > 1024 * 1024:
            raise ValueError(f"Oversized release file: {name}")
        text = data.decode("utf-8")
        if "\x00" in text or any(pattern.search(text) for pattern in SECRET_PATTERNS):
            raise ValueError(f"Binary content or credential signature: {name}")
        if name != MANIFEST:
            row = expected[name]
            if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Content hash mismatch: {name}")
        if path.suffix == ".py":
            tree = ast.parse(text, filename=name)
            compile(tree, name, "exec")  # Compile only; never execute the resulting code.
            parsed += 1
            if path.parent == ROOT / "code":
                imports = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imports.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imports.add(node.module.split(".")[0])
                unknown = imports - local_modules - sys.stdlib_module_names - EXTERNAL_MODULES
                if unknown:
                    raise ValueError(f"Unresolved import roots in {name}: {sorted(unknown)}")

    protected = json.loads((ROOT / "confirmation_source_manifest.json").read_text(encoding="utf-8"))
    for row in protected["files"]:
        content = (ROOT / "code" / row["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Confirmation adapter source hash mismatch: {row['file']}")
    print(f"PASS: {len(actual)} release files; {parsed} Python sources compile; hashes and imports match.")
    print("No research modules imported or executed.")


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or newer is required for release checks.")
    try:
        validate()
    except (ValueError, OSError, KeyError, SyntaxError) as error:
        raise SystemExit(f"FAIL: {error}") from error
