"""Build the private strict-OOF Edge Masked Graph-PPO notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
STAGE0 = WORKSPACE / "biohub_kaggle_stage0"
STAGE1 = WORKSPACE / "biohub_kaggle_stage1"
METRICS_ROOT = (
    WORKSPACE
    / "references"
    / "biohub-support-pack-core"
    / "repo"
    / "src"
    / "biohub_tracking"
)

PACKAGE_PATHS = {
    "biohub_kaggle_stage0/__init__.py": None,
    "biohub_kaggle_stage0/stage0_core.py": STAGE0 / "stage0_core.py",
    "biohub_kaggle_stage1/__init__.py": None,
    "biohub_kaggle_stage1/stage1_core.py": STAGE1 / "stage1_core.py",
    "biohub_kaggle_stage1/stage1_axial.py": STAGE1 / "stage1_axial.py",
    "biohub_kaggle_stage2/__init__.py": None,
    "biohub_kaggle_stage2/grouped_cache.py": ROOT / "grouped_cache.py",
    "biohub_kaggle_stage2/bc_data.py": ROOT / "bc_data.py",
    "biohub_kaggle_stage2/bc_model.py": ROOT / "bc_model.py",
    "biohub_kaggle_stage2/graph_edit_oracle.py": ROOT / "graph_edit_oracle.py",
    "biohub_kaggle_stage2/sequence_oof.py": ROOT / "sequence_oof.py",
    "biohub_kaggle_stage2/v40_residual.py": ROOT / "v40_residual.py",
    "biohub_kaggle_stage2/edge_residual_bc.py": ROOT / "edge_residual_bc.py",
    "biohub_kaggle_stage2/edge_residual_train.py": ROOT / "edge_residual_train.py",
    "biohub_kaggle_stage2/masked_graph_ppo.py": ROOT / "masked_graph_ppo.py",
    "biohub_kaggle_stage2/masked_graph_ppo_train.py": (
        ROOT / "masked_graph_ppo_train.py"
    ),
    "biohub_kaggle_stage2/official_edge_oof.py": ROOT / "official_edge_oof.py",
    "biohub_kaggle_stage2/official_ppo_oof.py": ROOT / "official_ppo_oof.py",
    "biohub_tracking/__init__.py": None,
    "biohub_tracking/metrics.py": METRICS_ROOT / "metrics.py",
    "biohub_tracking/division_metrics.py": METRICS_ROOT / "division_metrics.py",
}


def _code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


def _package_cell() -> str:
    files = {
        relative: "" if path is None else path.read_text(encoding="utf-8")
        for relative, path in PACKAGE_PATHS.items()
    }
    entries = ",\n".join(
        f"    {relative!r}: {source!r}"
        for relative, source in files.items()
    )
    return f"""
from pathlib import Path
import sys

SOURCE_ROOT = Path("/kaggle/working/biohub_masked_ppo_source")
PACKAGE_FILES = {{
{entries}
}}
for relative, source in PACKAGE_FILES.items():
    path = SOURCE_ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
sys.path.insert(0, str(SOURCE_ROOT))
print("Materialized source files:", len(PACKAGE_FILES))
"""


def build() -> Path:
    notebook = nbf.v4.new_notebook(
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "biohub_masked_graph_ppo": {
                "schema": "edge_ppo_strict_oof_v1",
                "private": True,
                "sequence_held_out": True,
                "division_head_enabled": False,
            },
        }
    )
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Biohub Edge Masked Graph-PPO: strict sequence OOF\n\n"
            "Each PPO fold starts from its own leakage-free BC fold, trains only "
            "on the opposite embryo, and is compared with that BC on the held-out "
            "embryo. Division and GAP actions remain hard-masked."
        ),
        _code(
            """
from pathlib import Path
import importlib.metadata
import importlib.util
import subprocess
import sys
import torch

required = ["zarr", "tracksdata", "polars"]
missing = [name for name in required if importlib.util.find_spec(name) is None]
polars_versions = {}
for distribution in ("polars", "polars-runtime-32"):
    try:
        polars_versions[distribution] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        polars_versions[distribution] = None
if missing or any(version != "1.42.0" for version in polars_versions.values()):
    wheel_dirs = sorted(
        path for path in Path("/kaggle/input").rglob("wheels")
        if path.is_dir()
    )
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-index",
        "--no-deps",
    ]
    for wheel_dir in wheel_dirs:
        command.extend(["--find-links", str(wheel_dir)])
    command.extend([
        "zarr>=3,<4",
        "tracksdata",
        "polars==1.42.0",
        "polars-runtime-32==1.42.0",
        "geff",
        "geff-spec<1.2",
        "bidict>=0.23.1",
        "psygnal>=0.14",
        "rich",
        "donfig>=0.8",
        "google-crc32c>=1.5",
        "numcodecs>=0.13,<0.16",
        "networkx>=3.2.1",
        "pydantic>=2.11",
        "annotated-types",
        "pydantic-core",
        "typing-extensions>=4.13",
        "typing-inspection",
        "markdown-it-py",
        "pygments",
        "deprecated",
        "msgpack",
        "wrapt",
        "rustworkx>=0.17.1",
        "sqlalchemy>=2",
    ])
    subprocess.check_call(command)
import numpy as np
import polars as pl
import scipy
if not hasattr(pl, "Float16"):
    raise RuntimeError(f"Incompatible Polars build: {pl.__version__}")
if not torch.cuda.is_available():
    raise RuntimeError("A Kaggle GPU is required")
print("NumPy / SciPy / Polars:", np.__version__, scipy.__version__, pl.__version__)
print("CUDA devices:", torch.cuda.device_count())
"""
        ),
        _code(_package_cell()),
        _code(
            """
from pathlib import Path
import json

from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.edge_residual_train import load_v40_graph_csvs
from biohub_kaggle_stage2.masked_graph_ppo import MaskedGraphPPOConfig
from biohub_kaggle_stage2.masked_graph_ppo_train import (
    MaskedGraphPPOTrainingConfig,
    train_masked_graph_ppo_oof_records,
)
from biohub_kaggle_stage2.official_ppo_oof import (
    evaluate_fold_ppo_official,
    write_official_ppo_oof_report,
)
from biohub_kaggle_stage2.sequence_oof import build_leave_one_embryo_out_folds

bc_reports = sorted(Path("/kaggle/input").rglob("official_edge_oof_report.json"))
bc_summaries = sorted(
    Path("/kaggle/input").rglob("edge_residual_oof_summary.json")
)
if len(bc_reports) != 1 or len(bc_summaries) != 1:
    raise FileNotFoundError(
        f"Expected one BC OOF report and one training summary, "
        f"found reports={bc_reports}, summaries={bc_summaries}"
    )
bc_report = json.loads(bc_reports[0].read_text())
bc_gate = bc_report["gate"]
if not bool(bc_gate.get("pass", False)):
    raise RuntimeError("Official BC OOF gate failed; PPO OOF is blocked")
BC_OOF_DIR = bc_summaries[0].parent

records = discover_cache_records(BC_OOF_DIR / "residual_caches", split="train")
if len(records) != 199:
    raise RuntimeError(f"Expected 199 residual caches, found {len(records)}")
v40_csvs = sorted(
    path for path in Path("/kaggle/input").rglob("submission.csv")
    if "v40-train-graph" in str(path).lower()
)
if len(v40_csvs) != 2:
    raise FileNotFoundError(f"Expected two V40 train CSVs, found {v40_csvs}")
graphs = load_v40_graph_csvs(v40_csvs)

ppo_config = MaskedGraphPPOConfig(
    uncertainty_budget_fraction=0.025,
    minimum_normalized_entropy=0.45,
    edit_penalty=0.002,
)
training_config = MaskedGraphPPOTrainingConfig(
    epochs=3,
    learning_rate=3e-5,
    ppo_updates_per_rollout=2,
    ppo=ppo_config,
)
OUTPUT_DIR = Path("/kaggle/working/biohub_masked_graph_ppo_oof")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
training_rows = train_masked_graph_ppo_oof_records(
    records,
    BC_OOF_DIR,
    bc_gate,
    OUTPUT_DIR,
    config=training_config,
)
"""
        ),
        _code(
            """
folds = build_leave_one_embryo_out_folds(records)
by_sample = {record.sample_id: record for record in records}
official_rows = []
for fold in folds:
    result = evaluate_fold_ppo_official(
        [by_sample[sample] for sample in fold.validation_samples],
        graphs,
        competition_root="/kaggle/input/competitions/biohub-cell-tracking-during-development",
        bc_checkpoint_path=BC_OOF_DIR / f"{fold.name}_edge_residual_best.pt",
        ppo_checkpoint_path=OUTPUT_DIR / f"{fold.name}_masked_graph_ppo.pt",
        ppo_config=ppo_config,
    )
    result["fold_name"] = fold.name
    official_rows.append(result)

report = write_official_ppo_oof_report(
    official_rows,
    OUTPUT_DIR / "official_ppo_oof_report.json",
)
print("PPO OOF gate:", report["gate"])
"""
        ),
    ]
    output = ROOT / "biohub_masked_graph_ppo_oof.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
