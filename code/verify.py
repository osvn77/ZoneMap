import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
from collections import defaultdict
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
OUTPUTS = {"integrity_manifest.json", "verification_report.json"}


def write_json(path: Path, data: dict[str, Any]) -> None:
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        stream.write(payload)
        temp = Path(stream.name)
    os.replace(temp, path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def inventory() -> list[Path]:
    paths = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_symlink():
            raise ValueError("symbolic link in release")
        if p.is_file():
            paths.append(p)
    return paths


@dataclass
class Catalog:
    definitions: dict[str, set[str]] = field(default_factory=dict)
    functions: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    sources: dict[str, int] = field(default_factory=dict)
    references: set[str] = field(default_factory=set)
    defects: list[str] = field(default_factory=list)

    def analyze(self, path: Path, body: str) -> None:
        name = relative(path)
        tree = ast.parse(body)
        symbols = set()
        tokens = tokenize.generate_tokens(io.StringIO(body).readline)
        useful = set()
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                self.defects.append(name + " comment")
            if tok.type in (tokenize.NAME, tokenize.STRING, tokenize.NUMBER):
                useful.add(tok.start[0])
        self.sources[name] = len(useful)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.references.add(node.module.split(".")[-1])
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                symbols.add(node.name)
            if isinstance(node, ast.FunctionDef):
                if (
                    len(node.body) == 1
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                ):
                    self.defects.append(name + " empty function")
                if len(list(ast.walk(node))) > 24:
                    key = ast.dump(
                        ast.Module(body=node.body, type_ignores=[]), include_attributes=False
                    )
                    self.functions[key].append(name + "." + node.name)
            if isinstance(node, ast.Pass):
                self.defects.append(name + " empty block")
            if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
                self.defects.append(name + " constant conditional")
        self.definitions[name] = symbols

    def check_modules(self) -> None:
        for key in self.definitions:
            path = Path(key)
            if path.parent.name != "moving_zone":
                continue
            if path.stem.startswith("__"):
                continue
            if path.stem not in self.references:
                self.defects.append("unreferenced " + key)
        for locations in self.functions.values():
            if len(locations) > 1:
                self.defects.append("identical bodies " + " ".join(locations))


def check_release(paths: list[Path]) -> Catalog:
    catalog = Catalog()
    patterns = [
        r"(?i)[a-z0-9_.+-]+@[a-z0-9.-]+[.][a-z]{2,}",
        r"(?i)(?:^|[\s'\"])/(?:users|home|root|tmp|private|var|opt)/",
        r"(?i)[a-z]:\\(?:users|windows)\\",
        r"(?i)(?:password|secret|access.token|api.key)\s*[:=]\s*['\"][^'\"]+",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    ]
    for path in paths:
        name = relative(path)
        if name in OUTPUTS:
            continue
        if (
            name != "README.md"
            and path.suffix.lower() in (".md", ".pyc", ".pt", ".npz", ".pdf", ".log")
            or set(path.parts) & {".github", "workflows", "__pycache__"}
        ):
            catalog.defects.append("excluded file " + name)
            continue
        text = path.read_text(encoding="utf-8")
        if any(re.search(expr, text, re.M) for expr in patterns):
            catalog.defects.append("sensitive text " + name)
        if path.suffix == ".py":
            if not path.is_relative_to(CODE):
                catalog.defects.append("source outside code")
            catalog.analyze(path, text)
    return catalog


def run_check(command: list[str]) -> str:
    if shutil.which(command[0]) is None:
        return "BLOCKED"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.run(command, cwd=CODE, capture_output=True, env=env, check=False)
    if process.returncode:
        sys.stderr.buffer.write(process.stdout)
        sys.stderr.buffer.write(process.stderr)
        return "FAIL"
    return "PASS"


def execute(temp: Path) -> dict[str, str]:
    commands = {
        "clinical_cli": [sys.executable, "-B", "-m", "moving_zone", "--help"],
        "expression_cli": [sys.executable, "-B", "-m", "moving_zone.expression", "--help"],
        "ruff": ["ruff", "check", "--no-cache", "."],
        "mypy": [
            "mypy",
            "--strict",
            "--cache-dir",
            str(temp / "types"),
            "moving_zone",
            "verify.py",
        ],
        "isort": ["isort", "--check-only", "."],
        "black": ["black", "--check", "."],
    }
    statuses = {key: run_check(cmd) for key, cmd in commands.items()}
    statuses["container_build"] = "BLOCKED" if not shutil.which("docker") else "NOT_RUN"
    return statuses


def check_symbols(catalog: Catalog) -> None:
    mapping = json.loads((ROOT / "claim_to_code.json").read_text())
    keys = set()
    for claim in mapping["claims"]:
        key = claim["id"]
        if key in keys or not claim["location"] or not claim["claim"]:
            raise ValueError("Invalid manuscript reference")
        keys.add(key)
        for ref in claim["implementation"]:
            module, symbol = ref.split(".")
            path = f"code/moving_zone/{module}.py"
            if symbol not in catalog.definitions.get(path, set()):
                catalog.defects.append("unknown symbol " + ref)
                continue
            catalog.references.add(module)
            if not callable(getattr(import_module("moving_zone." + module), symbol, None)):
                catalog.defects.append("missing callable " + ref)


def link_inventory(catalog: Catalog) -> list[dict[str, str]]:
    lines = (ROOT / "dataset_urls.txt").read_text().splitlines()
    sources = json.loads((ROOT / "source_checks.json").read_text())
    if len(lines) != len(set(lines)) or len(lines) != len(sources):
        catalog.defects.append("source count mismatch")
    records = []
    for line, source in zip(lines, sources, strict=True):
        parsed = urlsplit(line)
        if (
            parsed.scheme != "https"
            or parsed.netloc != source["host"]
            or parsed.query
            or parsed.fragment
        ):
            catalog.defects.append("unexpected data link")
        if source["resource"] != parsed.path.rsplit("/", 1)[-1]:
            catalog.defects.append("resource mismatch")
        records.append(
            {"host": parsed.netloc, "sha256": hashlib.sha256(line.encode()).hexdigest()}
        )
    return records


def build_manifest(catalog: Catalog, links: list[dict[str, str]]) -> dict[str, Any]:
    entries = []
    for path in inventory():
        name = relative(path)
        if name == "integrity_manifest.json":
            continue
        entries.append({"path": name, "bytes": path.stat().st_size, "sha256": sha(path)})
    return {
        "algorithm": "SHA-256",
        "scope": "All files except this manifest",
        "files": entries,
        "dataset_entries": links,
        "source_lines_with_names_numbers_or_strings": catalog.sources,
        "total": sum(catalog.sources.values()),
        "audit_findings": catalog.defects,
    }


def validate_manifest() -> bool:
    data = json.loads((ROOT / "integrity_manifest.json").read_text())
    expected = {p["path"]: p["sha256"] for p in data["files"]}
    actual = {relative(p): sha(p) for p in inventory() if p.name != "integrity_manifest.json"}
    return actual == expected


def main() -> int:
    if sys.argv[1:] == ["--check"]:
        return 0 if validate_manifest() else 1
    with tempfile.TemporaryDirectory() as d:
        checks = execute(Path(d))
    catalog = check_release(inventory())
    links = link_inventory(catalog)
    check_symbols(catalog)
    checks["mapping_targets"] = (
        "FAIL"
        if any(x.startswith(("unknown symbol", "missing callable")) for x in catalog.defects)
        else "PASS"
    )
    catalog.check_modules()
    checks["source_scan"] = "FAIL" if catalog.defects else "PASS"
    if catalog.defects:
        sys.stderr.write("\n".join(catalog.defects) + "\n")
    ok = all(value == "PASS" for key, value in checks.items() if key != "container_build")
    report = {
        "status": "PARTIALLY_VERIFIED" if ok else "UNVERIFIED",
        "scope": "Package structure, importable manuscript references, command interfaces and static checks. Public file coverage is recorded in public_data_audit.json.",
        "checks": checks,
        "clinical_cohort_analysis": "BLOCKED",
        "reason": "Restricted study records and partner annotations are absent.",
    }
    write_json(ROOT / "verification_report.json", report)
    write_json(ROOT / "integrity_manifest.json", build_manifest(catalog, links))
    return 0 if ok and validate_manifest() else 1


if __name__ == "__main__":
    raise SystemExit(main())
