"""Write the CLMBR fingerprints for the trimmed OMOP data, from YOUR full release.

Needs your own approved copy of the full EHRSHOT release. The output goes to
data/clmbr/clmbr_features.pkl (gitignored) and must never be shared; see
ehrgraph.data.clmbr_export and DATA_ACCESS.md.

Run: uv run python scripts/export_clmbr_for_trimmed.py [ASSETS_DIR] [TASK ...]
"""

import sys
from pathlib import Path

from ehrgraph.data.clmbr_export import FILENAME, export_for_trimmed
from ehrgraph.project import setup

DEFAULT_ASSETS = Path.home() / "ehrshot-data" / "EHRSHOT_ASSETS"
DEFAULT_TASKS = [
    "guo_los",
    "new_hypertension",
    "new_acutemi",
    "new_celiac",
    "new_hyperlipidemia",
    "new_lupus",
    "new_pancan",
]

if __name__ == "__main__":
    assets = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ASSETS
    tasks = sys.argv[2:] or DEFAULT_TASKS
    p = setup()
    print(export_for_trimmed(assets, p.data, p.home / "clmbr" / FILENAME, tasks))
