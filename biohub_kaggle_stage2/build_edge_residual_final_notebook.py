"""Build final all-sequence BC training after the official OOF gate."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from biohub_kaggle_stage2.build_edge_residual_oof_notebook import (
    _code,
    _markdown,
    _package_cell,
)


ROOT = Path(__file__).resolve().parent


def build() -> Path:
    notebook = nbf.v4.new_notebook(
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "biohub_edge_residual_final": {
                "schema": "v40_edge_residual_final_bc_v1",
                "private": True,
                "all_training_sequences": True,
                "requires_official_oof_gate": True,
                "division_head_enabled": False,
            },
        }
    )
    notebook.cells = [
        _markdown(
            """
# Biohub V40 Edge Residual BC: final all-sequence fit

This private run is intentionally separate from OOF to stay below Kaggle's
runtime limit. It refuses to train unless every official outer fold passed,
then fits the frozen Edge-only policy on all 199 complete FOV sequences and
exports the BC initialization for Masked Graph-PPO.
"""
        ),
        _code(
            """
from pathlib import Path
import importlib.metadata
import importlib.util
import subprocess
import sys

required = ["zarr", "tracksdata", "polars", "ilpy", "pyscipopt"]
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
    if not wheel_dirs:
        raise RuntimeError(f"Missing offline wheels for {missing}")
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
        "ilpy",
        "pyscipopt",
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
import torch
if not hasattr(pl, "Float16"):
    raise RuntimeError(f"Incompatible Polars build: {pl.__version__}")
if not torch.cuda.is_available():
    raise RuntimeError("A Kaggle GPU is required")
print("NumPy / SciPy / Polars:", np.__version__, scipy.__version__, pl.__version__)
print("GPU:", torch.cuda.get_device_name(0))
"""
        ),
        _code(_package_cell()),
        _code(
            """
from pathlib import Path
import json
import numpy as np
import shutil

from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.edge_residual_train import (
    EdgeResidualTrainingConfig,
    consensus_edge_residual_decode_config,
    train_edge_residual_final,
)
from biohub_kaggle_stage2.official_edge_oof import export_ppo_initialization

reports = sorted(Path("/kaggle/input").rglob("official_edge_oof_report.json"))
oof_summaries = sorted(
    Path("/kaggle/input").rglob("edge_residual_oof_summary.json")
)
if len(reports) != 1 or len(oof_summaries) != 1:
    raise FileNotFoundError(
        f"Expected one official OOF report and one training summary, "
        f"found reports={reports}, summaries={oof_summaries}"
    )
oof_root = oof_summaries[0].parent
report = json.loads(reports[0].read_text(encoding="utf-8"))
if not bool(report.get("gate", {}).get("pass", False)):
    raise RuntimeError("Official Edge OOF gate failed; final BC/PPO is blocked")

summary_path = oof_summaries[0]
oof_summary = json.loads(summary_path.read_text(encoding="utf-8"))
cache_root = oof_root / "residual_caches"
if not cache_root.is_dir():
    cache_archive = oof_root / "residual_caches.zip"
    if not cache_archive.is_file():
        raise FileNotFoundError(
            "Expected residual_caches/ or residual_caches.zip in the OOF "
            f"artifact, found neither under {oof_root}"
        )
    cache_root = Path("/kaggle/working/final_bc_residual_caches")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=False)
    shutil.unpack_archive(str(cache_archive), str(cache_root), format="zip")
    print(f"Extracted residual caches: {cache_archive} -> {cache_root}")

records = discover_cache_records(cache_root, split="train")
if len(records) != 199:
    raise RuntimeError(f"Expected 199 residual caches, found {len(records)}")

best_epochs = [
    int(fold_result["best_epoch"])
    for fold_result in oof_summary["folds"]
]
final_epochs = max(1, int(round(float(np.median(best_epochs)))))
decode_config = consensus_edge_residual_decode_config(oof_summary["folds"])
training_config = EdgeResidualTrainingConfig(
    epochs=8,
    patience=3,
    minimum_overlay_node_fraction=0.99,
    minimum_overlay_edge_fraction=0.95,
    minimum_overlay_safe_source_fraction=0.99,
)
output_dir = Path("/kaggle/working/biohub_v40_edge_residual_final")
output_dir.mkdir(parents=True, exist_ok=True)
checkpoint = train_edge_residual_final(
    records,
    output_dir,
    epochs=final_epochs,
    decode_config=decode_config,
    config=training_config,
)
ppo_init = export_ppo_initialization(
    checkpoint,
    report["gate"],
    output_dir / "biohub_masked_graph_ppo_init.pt",
)
final_summary = {
    "schema": "biohub_v40_edge_residual_final_v1",
    "records": len(records),
    "embryos": sorted({record.embryo_id for record in records}),
    "epochs": final_epochs,
    "decode_config": decode_config,
    "official_oof_gate": report["gate"],
    "checkpoint": checkpoint.name,
    "ppo_initialization": ppo_init.name,
    "division_head_enabled": False,
    "gap_head_enabled": False,
}
(output_dir / "final_training_summary.json").write_text(
    json.dumps(final_summary, indent=2),
    encoding="utf-8",
)
print(json.dumps(final_summary, indent=2))
"""
        ),
    ]
    output = ROOT / "biohub_v40_edge_residual_final_bc.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
