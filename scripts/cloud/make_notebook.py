"""Write scripts/cloud/colab_session.ipynb: CODE ONLY, no data, no outputs.

Run: python3 scripts/cloud/make_notebook.py
"""

import json
from pathlib import Path


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": s.strip("\n").splitlines(True),
    }


DOWNLOAD = """
from google.colab import files
files.download(info["zip"])
"""

cells = [
    md("""
# Temporary GPU run (code only)

Runs the jobs in `docs/cloud-run-plan.md` on derived arrays uploaded to this runtime's own disk.
**No Drive is mounted.** Only aggregate progress lines are printed. When finished: download the
packs, run the last cell (deletes everything), then *Runtime > Disconnect and delete runtime*.
"""),
    code("""
!nvidia-smi -L
!pip -q install torch_geometric
import sys, zipfile, json
from pathlib import Path
import torch, torch_geometric
print("torch", torch.__version__, "| pyg", torch_geometric.__version__, "| cuda", torch.cuda.is_available())
"""),
    md("""
## Upload first (Files panel, *Upload to session storage*): `manifest.json`, `code.zip`, every `part_XX.npz`
"""),
    code("""
ROOT, OUT = Path("/content"), Path("/content/out")
OUT.mkdir(exist_ok=True)
zipfile.ZipFile(ROOT / "code.zip").extractall(ROOT / "code")
sys.path.insert(0, str(ROOT / "code"))
import runner
D = runner.Data(ROOT)   # raises if any file's hash differs from the manifest
print({t: D.info[t]["n"] for t in runner.TASKS}, "| parts verified:", len(D.manifest["parts"]))
"""),
    md("## J0 check (stop here if `ok` is False)"),
    code("""
env = runner.j0(D, OUT)
print(json.dumps(env, indent=1))
assert env["ok"], "J0 failed: do not continue"
"""),
    md(
        "## J1 tuning (two label budgets), then one extension step if a best value sits on a grid edge"
    ),
    code(
        """
res = runner.j1(D, OUT)
print(res)
if res["on_grid_edge"]:
    runner.j1(D, OUT, models=list(res["on_grid_edge"]), grids=runner.extended_grids(res["on_grid_edge"]))
    res = runner.select_hparams(OUT / "J1_tuning.csv", OUT)
    print("after one extension:", res)
HP = res["hparams"]
info = runner.pack(OUT, ["J0_env.json", "J1_tuning.csv", "hparams.json"], "pack_J1")
"""
        + DOWNLOAD
    ),
    md("## J2a primary block (20 seeds)"),
    code(
        """
runner.j2a(D, OUT, HP)
runner.sanity(OUT)
info = runner.pack(OUT, ["J2a_primary.csv", "J2a_scores.npz"], "pack_J2a")
"""
        + DOWNLOAD
    ),
    md("## J2b confirmatory block (5 seeds)"),
    code(
        """
runner.j2b(D, OUT, HP)
runner.sanity(OUT)
info = runner.pack(OUT, ["J2b_confirmatory.csv", "J2b_scores.npz"], "pack_J2b")
"""
        + DOWNLOAD
    ),
    md("## J4 inductive check (20 seeds)"),
    code(
        """
runner.j4(D, OUT, HP)
runner.sanity(OUT)
info = runner.pack(OUT, ["J4_inductive.csv", "J4_scores.npz"], "pack_J4")
"""
        + DOWNLOAD
    ),
    md("## J5 dose-response"),
    code(
        """
runner.j5(D, OUT, HP)
runner.sanity(OUT)
info = runner.pack(OUT, ["J5_dose.csv"], "pack_J5")
"""
        + DOWNLOAD
    ),
    md("## J3 graph variants"),
    code(
        """
runner.j3(D, OUT, HP)
runner.sanity(OUT)
info = runner.pack(OUT, ["J3_variants.csv"], "pack_J3")
"""
        + DOWNLOAD
    ),
    md("## Finish: only after every pack is downloaded and its hash checked on the laptop"),
    code("""
import shutil
shutil.rmtree(OUT, ignore_errors=True)
shutil.rmtree(ROOT / "code", ignore_errors=True)
for f in list(ROOT.glob("part_*.npz")) + [ROOT / "manifest.json", ROOT / "code.zip"] + list(ROOT.glob("pack_*.zip")):
    f.unlink(missing_ok=True)
print("left in /content:", sorted(p.name for p in ROOT.iterdir()))
"""),
]
for i, c in enumerate(cells):
    c["id"] = f"c{i:02d}"
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
Path(__file__).with_name("colab_session.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
