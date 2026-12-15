"""Every file read or written must name its encoding.

This exists because the same mistake has now been made twice in this
project, and both times it passed on the machine that wrote the code and
failed on the machine that ran it.

`open()`, `Path.read_text()` and `Path.write_text()` default to the
platform's locale encoding, which is UTF-8 on Linux and macOS and cp1252 on
most Windows installs. Source files here contain em dashes, en dashes and
club names with accents, so a default-encoding read of any of them dies on
Windows with `UnicodeDecodeError: 'charmap' codec can't decode byte 0x8f`,
while being perfectly fine everywhere else.

The reference CSVs are read with `utf-8-sig` for a related reason: Excel
writes a byte-order mark, and without that codec the first column name
silently acquires an invisible prefix and stops matching.

Rather than trusting review to catch it, this walks the source with `ast`
and fails on any call that leaves the encoding to the platform.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT_CALLS = {"read_text", "write_text", "open"}


def source_files() -> list[Path]:
    files = []
    for folder in ("src", "app", "tests"):
        files += sorted((ROOT / folder).rglob("*.py"))
    files += sorted(ROOT.glob("scratch_*.py"))
    return files


def is_binary_mode(call: ast.Call) -> bool:
    """A binary-mode open takes no encoding, so it is not a finding."""
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            if "b" in arg.value:
                return True
    return False


def findings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (node.func.attr if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", None))
        if name not in TEXT_CALLS:
            continue
        if any(k.arg == "encoding" for k in node.keywords):
            continue
        if is_binary_mode(node):
            continue
        # `Path.read_text()` takes no positional argument, so a call that
        # passes one belongs to something else -- BronzeCache.read_text(url)
        # reads a gzipped file and names its own encoding inside.
        if name == "read_text" and node.args:
            continue
        try:
            where = path.relative_to(ROOT)
        except ValueError:
            where = path
        out.append(f"{where}:{node.lineno} {name}()")
    return out


@pytest.mark.parametrize("path", source_files(),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_no_file_call_leaves_the_encoding_to_the_platform(path):
    problems = findings(path)
    assert not problems, (
        "these default to the locale encoding, which is cp1252 on Windows "
        "and fails on the first em dash: " + "; ".join(problems))


def test_the_scan_actually_detects_the_mistake(tmp_path):
    """Guards the scan: a check that cannot fail is not a check."""
    bad = tmp_path / "bad.py"
    bad.write_text("from pathlib import Path\n"
                   "Path('x').read_text()\n"
                   "Path('y').write_text('hi')\n"
                   "open('z').read()\n", encoding="utf-8")
    assert len(findings(bad)) == 3


def test_the_scan_ignores_a_method_of_ours_that_shares_the_name(tmp_path):
    """BronzeCache.read_text(url) is ours and handles its own encoding;
    pathlib's read_text takes no positional argument."""
    ours = tmp_path / "ours.py"
    ours.write_text("self.cache.read_text(url)\n", encoding="utf-8")
    assert not findings(ours)


def test_the_scan_accepts_an_explicit_encoding(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("from pathlib import Path\n"
                    "Path('x').read_text(encoding='utf-8')\n",
                    encoding="utf-8")
    assert not findings(good)


def test_the_scan_allows_binary_mode(tmp_path):
    """A binary read takes no encoding argument."""
    binary = tmp_path / "binary.py"
    binary.write_text("open('x', 'rb').read()\n", encoding="utf-8")
    assert not findings(binary)
