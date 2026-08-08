"""Build the private CPU-only recovery notebook for Edge-residual OOF scoring."""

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
            "language_info": {"name": "python", "version": "3.12"},
            "biohub_edge_residual_recovery": {
                "schema": "v40_edge_residual_oof_recovery_v1",
                "private": True,
                "cpu_only": True,
                "reuses_completed_fold_checkpoints": True,
            },
        }
    )
    notebook.cells = [
        _markdown(
            """
# Biohub V40 Edge Residual OOF: official-score recovery

This private CPU-only run reuses the completed fold checkpoints and 199 native
caches from OOF version 2. It repairs the Polars/TracksData compatibility issue
and executes only the official whole-sequence scoring gate. No model is retrained.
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
        raise RuntimeError(
            f"Missing offline wheels; modules={missing}, "
            f"Polars distributions={polars_versions}"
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
import tracksdata as td

if not hasattr(pl, "Float16"):
    raise RuntimeError(f"Incompatible Polars build: {pl.__version__}")
print(
    "NumPy / SciPy / Polars / TracksData:",
    np.__version__,
    scipy.__version__,
    pl.__version__,
    getattr(td, "__version__", "unknown"),
)
"""
        ),
        _code(_package_cell()),
        _code(
            """
from pathlib import Path
import json
import shutil
import torch

from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.edge_residual_train import load_v40_graph_csvs
from biohub_kaggle_stage2.official_edge_oof import (
    evaluate_fold_official,
    write_official_oof_report,
)
from biohub_kaggle_stage2.sequence_oof import (
    build_leave_one_embryo_out_folds,
)

input_root = Path("/kaggle/input")
oof_summaries = sorted(input_root.rglob("edge_residual_oof_summary.json"))
if len(oof_summaries) != 1:
    raise FileNotFoundError(
        "Expected the failed OOF version-2 output to be mounted exactly once, "
        f"found {oof_summaries}"
    )
oof_root = oof_summaries[0].parent
oof_summary = json.loads(oof_summaries[0].read_text(encoding="utf-8"))
if oof_summary.get("sequence_oof_sha256") != (
    "ea83dc3b51e1d375843b90adb1520c1c182a2a4da883374ca73d7ab18eda581f"
):
    raise RuntimeError("Unexpected OOF artifact hash; refusing mixed-run recovery")

audit_paths = sorted(input_root.rglob("v40_native_cache_audit.json"))
if len(audit_paths) != 1:
    raise FileNotFoundError(f"Expected one native-cache audit, found {audit_paths}")
native_audit = json.loads(audit_paths[0].read_text(encoding="utf-8"))
if native_audit.get("failed_samples"):
    raise RuntimeError(
        f"Native-cache audit failed: {native_audit['failed_samples']}"
    )

cache_root = oof_root / "residual_caches"
if not cache_root.is_dir():
    cache_archive = oof_root / "residual_caches.zip"
    if not cache_archive.is_file():
        raise FileNotFoundError(
            "Expected residual_caches/ or residual_caches.zip in the recovered "
            f"OOF artifact, found neither under {oof_root}"
        )
    cache_root = Path("/kaggle/working/recovered_residual_caches")
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=False)
    shutil.unpack_archive(str(cache_archive), str(cache_root), format="zip")
    print(f"Extracted recovered caches: {cache_archive} -> {cache_root}")

records = discover_cache_records(cache_root, split="train")
if len(records) != 199:
    raise RuntimeError(f"Expected 199 recovered caches, found {len(records)}")

v40_csvs = sorted(
    path for path in input_root.rglob("submission.csv")
    if "v40-train-graph" in str(path).lower()
)
if len(v40_csvs) != 2:
    raise FileNotFoundError(f"Expected two V40 train CSVs, found {v40_csvs}")
graphs = load_v40_graph_csvs(v40_csvs)
if len(graphs) != 199:
    raise RuntimeError(f"Expected 199 V40 graphs, found {len(graphs)}")

competition_root = (
    input_root
    / "competitions"
    / "biohub-cell-tracking-during-development"
)
folds = build_leave_one_embryo_out_folds(records)
by_sample = {record.sample_id: record for record in records}
output_dir = Path("/kaggle/working/biohub_v40_edge_residual_recovery")
output_dir.mkdir(parents=True, exist_ok=True)

official_results = []
for fold in folds:
    checkpoint = oof_root / f"{fold.name}_edge_residual_best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing recovered checkpoint: {checkpoint}")
    result = evaluate_fold_official(
        [by_sample[sample] for sample in fold.validation_samples],
        graphs,
        competition_root=competition_root,
        checkpoint_path=checkpoint,
        device=torch.device("cpu"),
    )
    result["fold_name"] = fold.name
    official_results.append(result)
    (output_dir / f"{fold.name}_official_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(f"Official fold complete: {fold.name}", flush=True)

report = write_official_oof_report(
    official_results,
    output_dir / "official_edge_oof_report.json",
)
recovery_summary = {
    "schema": "v40_edge_residual_oof_recovery_v1",
    "source_sequence_oof_sha256": oof_summary["sequence_oof_sha256"],
    "records": len(records),
    "folds": [fold.name for fold in folds],
    "device": "cpu",
    "polars_version": pl.__version__,
    "gate": report["gate"],
    "retrained": False,
}
(output_dir / "recovery_summary.json").write_text(
    json.dumps(recovery_summary, indent=2),
    encoding="utf-8",
)
print("Official OOF gate:", report["gate"])
"""
        ),
    ]
    output = ROOT / "biohub_v40_edge_residual_oof_recovery.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
