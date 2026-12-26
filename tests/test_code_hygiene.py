"""Automated engineering hygiene, modularity line-budget, anti-stub, and language-budget gate."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIRS = [ROOT / "crates", ROOT / "python", ROOT / "cpp", ROOT / "benchmarks"]
ROOT_SRC_FILES = [ROOT / "run.py"]
TEST_DIRS = [ROOT / "tests"]
CODE_EXTS = {".rs", ".py", ".cpp", ".h"}
FORBIDDEN_NAME_PARTS = ("phase1", "v2", "temp", "fix")
STUB_RE = re.compile(r"\b(TODO|FIXME|unimplemented!|todo!)\b|^\s*pass\s*$")
DEAD_LET_RE = re.compile(r"\blet\s+_\w*\s*=")
SRC_HARD_CAP = 150
SRC_AVG_CAP = 135.0
TEST_HARD_CAP = 180


def _iter_files(dirs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for base in dirs:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in CODE_EXTS:
                continue
            if any(part in {"target", ".venv", "__pycache__"} for part in p.parts):
                continue
            files.append(p)
    return files


def test_line_limits_naming_and_zero_stubs() -> None:
    violations: list[str] = []
    src_files = _iter_files(SRC_DIRS) + [p for p in ROOT_SRC_FILES if p.exists()]
    src_lengths: list[int] = []
    for p in src_files:
        low_name = p.name.lower()
        for bad in FORBIDDEN_NAME_PARTS:
            if bad in low_name:
                violations.append(f"Forbidden filename token '{bad}' in {p.relative_to(ROOT)}")
        lines = p.read_text(encoding="utf-8").splitlines()
        src_lengths.append(len(lines))
        if len(lines) > SRC_HARD_CAP:
            violations.append(f"Source line budget exceeded in {p.relative_to(ROOT)}: {len(lines)}L > {SRC_HARD_CAP}L")
        for idx, line in enumerate(lines, start=1):
            if STUB_RE.search(line):
                violations.append(f"Stub marker in {p.relative_to(ROOT)}:{idx}: {line.strip()}")

    avg_lines = sum(src_lengths) / max(len(src_lengths), 1)
    if avg_lines > SRC_AVG_CAP:
        violations.append(f"Source average length {avg_lines:.1f}L > {SRC_AVG_CAP:.1f}L")

    # Enforce zero dead `let _ =` / `let _var =` pipeline discards in macro_step.rs
    macro_path = ROOT / "crates" / "rt-turb-core" / "src" / "macro_step.rs"
    for idx, line in enumerate(macro_path.read_text(encoding="utf-8").splitlines(), start=1):
        code_part = line.split("//", 1)[0]
        if DEAD_LET_RE.search(code_part):
            violations.append(f"Dead wiring in macro_step.rs:{idx}: {line.strip()}")

    for p in _iter_files(TEST_DIRS):
        lines = p.read_text(encoding="utf-8").splitlines()
        if len(lines) > TEST_HARD_CAP:
            violations.append(f"Test line budget exceeded in {p.relative_to(ROOT)}: {len(lines)}L > {TEST_HARD_CAP}L")

    assert not violations, "Hygiene violations:\n" + "\n".join(violations)


def test_zero_typescript_and_language_budget() -> None:
    ts_files = [
        p
        for base in SRC_DIRS
        for p in base.rglob("*")
        if p.is_file() and p.suffix in {".ts", ".tsx"} and "target" not in p.parts
    ]
    assert not ts_files, f"Unexpected TypeScript files in core: {ts_files}"

    counts = {".rs": 0, ".py": 0, ".cpp": 0}
    for p in _iter_files(SRC_DIRS):
        if "tests" in p.parts:
            continue
        if p.suffix in counts:
            counts[p.suffix] += len(p.read_text(encoding="utf-8").splitlines())
    total = sum(counts.values())
    assert total > 0
    rs_pct = 100.0 * counts[".rs"] / total
    py_pct = 100.0 * counts[".py"] / total
    cpp_pct = 100.0 * counts[".cpp"] / total
    assert 50.0 <= rs_pct <= 78.0, f"Rust ratio out of band: {rs_pct:.1f}%"
    assert 18.0 <= py_pct <= 45.0, f"Python ratio out of band: {py_pct:.1f}%"
    assert 2.0 <= cpp_pct <= 12.0, f"C++ ratio out of band: {cpp_pct:.1f}%"
