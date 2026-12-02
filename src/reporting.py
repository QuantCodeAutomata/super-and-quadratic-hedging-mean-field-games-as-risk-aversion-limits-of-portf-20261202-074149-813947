"""Small helpers shared by every ``exp.*`` script for saving results.

Only aggregate, non-time-indexed summary numbers are ever written here (no
path- or time-indexed arrays), and only static Matplotlib figures (.png).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_json(name: str, payload: dict[str, Any]) -> Path:
    """Write ``payload`` (aggregate metrics only) as ``results/<name>.json``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_default))
    return path


def _default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def save_figure(name: str) -> Path:
    """Save the current Matplotlib figure as ``results/<name>.png`` and close it."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
