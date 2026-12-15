"""Checks on the things that only break once the app is deployed.

A deployment failure is uniquely annoying to debug: the stack trace appears
in a log you have to go and find, the cause is almost always packaging
rather than code, and nothing locally reproduces it because the local
machine has the package installed and the path already set up.

So these tests reproduce it deliberately. The important one starts a fresh
interpreter with `src/` deliberately absent from the path -- which is the
state Streamlit Cloud is in if the local package fails to install -- and
asserts the app still imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"


def run_isolated(code: str) -> subprocess.CompletedProcess:
    """Run code with only app/ importable -- no src/, no installed package.

    PYTHONPATH is replaced rather than appended to, and the working
    directory is somewhere unrelated, so nothing leaks in from the
    developer's environment.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(APP)
    env.pop("NRL_DATA_DIR", None)
    return subprocess.run([sys.executable, "-c", code], env=env,
                          cwd=str(ROOT.parent), capture_output=True,
                          text=True, encoding="utf-8", timeout=120)


def test_the_bootstrap_finds_src_when_nrl_is_missing(monkeypatch):
    """The branch that matters, tested without depending on the ambient
    environment.

    An earlier version of this test tried to prove the point by launching a
    subprocess with `src/` off the path and asserting `import nrl` failed.
    That only works on a machine where the package is NOT installed. On a
    development machine it is installed into the virtualenv with `pip
    install -e .`, site-packages wins over any PYTHONPATH, `import nrl`
    succeeds, and the test fails while the code is perfectly fine.

    So the premise is simulated instead of arranged: make `find_spec`
    report `nrl` as missing and check the function then locates the
    project's own `src/`.
    """
    import importlib.util

    import bootstrap

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    added = bootstrap.ensure_src_on_path()
    assert added == ROOT / "src"
    assert str(ROOT / "src") in sys.path


def test_the_bootstrap_reports_nothing_when_it_changed_nothing(monkeypatch):
    import importlib.util

    import bootstrap

    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: object())
    assert bootstrap.ensure_src_on_path() is None


def test_the_bootstrap_is_a_no_op_when_the_package_is_installed():
    """It must not shadow a real installation with the working tree."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); import bootstrap; "
         "print(bootstrap.ADDED)" % str(APP)],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
        env={**os.environ, "PYTHONPATH": f"{APP}{os.pathsep}{ROOT / 'src'}"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None"


@pytest.mark.parametrize("module", ["data", "charts", "tables", "explain"])
def test_every_app_module_imports_on_a_bare_interpreter(module):
    """A smoke test on a fresh interpreter with only app/ on PYTHONPATH.

    It does not prove the package is absent -- an installed `nrl` is still
    reachable through site-packages, which no PYTHONPATH can hide. What it
    does catch is the ordinary way these modules break: a syntax error, a
    missing dependency, or an import that only resolved because something
    earlier in the test session had already imported it.
    """
    result = run_isolated(f"import bootstrap; import {module}")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("page", ["Home.py", "pages/1_Seasons.py",
                                  "pages/2_Scorigami.py",
                                  "pages/3_Models.py"])
def test_every_page_imports_the_bootstrap_before_nrl(page):
    """Streamlit runs only the selected page's script, so a deep link to a
    page cannot rely on the entry script having run first."""
    lines = (APP / page).read_text(encoding="utf-8").splitlines()
    positions = {}
    for i, line in enumerate(lines):
        if line.startswith("import bootstrap"):
            positions.setdefault("bootstrap", i)
        if line.startswith(("import nrl", "from nrl")) or "app_data" in line:
            positions.setdefault("uses_nrl", i)
    assert "bootstrap" in positions, f"{page} does not import bootstrap"
    if "uses_nrl" in positions:
        assert positions["bootstrap"] < positions["uses_nrl"], page


# --- the deployment files -------------------------------------------------


def test_requirements_exists_and_installs_the_project():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and not l.startswith("#")]
    assert "." in lines, "requirements.txt must install the repo itself"
    assert any(l.startswith("streamlit") for l in lines)
    assert any(l.startswith("plotly") for l in lines)


def test_the_streamlit_config_parses():
    config = tomllib.loads(
        (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert "theme" in config
    assert config["theme"]["base"] in ("light", "dark")


def test_the_duckdb_file_is_not_committed():
    """It stores each table as a view over an absolute path, so it works on
    the machine that built it and nowhere else."""
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/gold/*.duckdb" in ignore or "*.duckdb" in ignore


def test_the_silver_warehouse_is_not_ignored():
    """It is the data the deployed app reads; ignoring it ships an empty
    dashboard."""
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/silver" not in ignore.replace("# data/silver", "")


def test_bronze_is_ignored():
    """Raw fetched HTML: regenerable, large, and not ours to redistribute."""
    assert "data/bronze/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
