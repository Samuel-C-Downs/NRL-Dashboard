"""Make `import nrl` work however the app was started.

Locally the package is installed into the virtualenv with `pip install -e .`,
so `src/` is on the path and this does nothing. Deployed, that is not
guaranteed: Streamlit Cloud installs `requirements.txt` and runs the entry
script, and if the local package did not install for any reason, every page
dies on `ModuleNotFoundError: nrl` with no indication that the cause is
packaging rather than code.

So this finds the repo root by walking up for a `src/nrl` directory and puts
`src/` on the path if it is not already importable. It is a no-op in a
correctly installed environment, which is the point: the fallback costs
nothing when it is not needed, and the alternative is a deployment that
fails opaquely.

Every page imports this first, before anything that reaches into `nrl`.
Streamlit runs only the selected page's script, not the entry script, so a
deep link to a page cannot rely on the entry script having run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def ensure_src_on_path() -> Path | None:
    """Put the project's `src/` on sys.path. Returns it if it was added."""
    if importlib.util.find_spec("nrl") is not None:
        return None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "src"
        if (candidate / "nrl" / "__init__.py").exists():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    return None


ADDED = ensure_src_on_path()
