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
                          text=True, timeout=120)


def test_nrl_is_not_importable_without_help():
    """Guards the test below: if `nrl` imported anyway, that test would
    pass without proving anything."""
    result = run_isolated("import nrl")
    assert result.returncode != 0
    assert "No module named 'nrl'" in result.stderr


def test_the_bootstrap_makes_nrl_importable():
    result = run_isolated(
        "import bootstrap; import nrl.queries as q; print(q.VIEWS[0])")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_the_bootstrap_is_a_no_op_when_the_package_is_installed():
    """It must not shadow a real installation with the working tree."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); import bootstrap; "
         "print(bootstrap.ADDED)" % str(APP)],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": f"{APP}{os.pathsep}{ROOT / 'src'}"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None"


@pytest.mark.parametrize("module", ["data", "charts", "tables", "explain"])
def test_every_app_module_imports_on_a_bare_interpreter(module):
    """Without src/ on the path, the way a deployment would start."""
    result = run_isolated(f"import bootstrap; import {module}")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("page", ["Home.py", "pages/1_Seasons.py",
                                  "pages/2_Scorigami.py",
                                  "pages/3_Models.py"])
def test_every_page_imports_the_bootstrap_before_nrl(page):
    """Streamlit runs only the selected page's script, so a deep link to a
    page cannot rely on the entry script having run first."""
    lines = (APP / page).read_text().splitlines()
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
    text = (ROOT / "requirements.txt").read_text()
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and not l.startswith("#")]
    assert "." in lines, "requirements.txt must install the repo itself"
    assert any(l.startswith("streamlit") for l in lines)
    assert any(l.startswith("plotly") for l in lines)


def test_the_streamlit_config_parses():
    config = tomllib.loads(
        (ROOT / ".streamlit" / "config.toml").read_text())
    assert "theme" in config
    assert config["theme"]["base"] in ("light", "dark")


def test_the_duckdb_file_is_not_committed():
    """It stores each table as a view over an absolute path, so it works on
    the machine that built it and nowhere else."""
    ignore = (ROOT / ".gitignore").read_text()
    assert "data/gold/*.duckdb" in ignore or "*.duckdb" in ignore


def test_the_silver_warehouse_is_not_ignored():
    """It is the data the deployed app reads; ignoring it ships an empty
    dashboard."""
    ignore = (ROOT / ".gitignore").read_text()
    assert "data/silver" not in ignore.replace("# data/silver", "")


def test_bronze_is_ignored():
    """Raw fetched HTML: regenerable, large, and not ours to redistribute."""
    assert "data/bronze/" in (ROOT / ".gitignore").read_text()
