"""Build the private V40 Edge-residual OOF and BC training notebook."""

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

PACKAGE_FILES = {
    "biohub_kaggle_stage0/__init__.py": "",
    "biohub_kaggle_stage0/stage0_core.py": (
        STAGE0 / "stage0_core.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage1/__init__.py": "",
    "biohub_kaggle_stage1/stage1_core.py": (
        STAGE1 / "stage1_core.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage1/stage1_axial.py": (
        STAGE1 / "stage1_axial.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/__init__.py": "",
    "biohub_kaggle_stage2/grouped_cache.py": (
        ROOT / "grouped_cache.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/bc_data.py": (
        ROOT / "bc_data.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/bc_model.py": (
        ROOT / "bc_model.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/graph_edit_oracle.py": (
        ROOT / "graph_edit_oracle.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/sequence_oof.py": (
        ROOT / "sequence_oof.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/v40_residual.py": (
        ROOT / "v40_residual.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/v40_native_cache.py": (
        ROOT / "v40_native_cache.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/edge_residual_bc.py": (
        ROOT / "edge_residual_bc.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/edge_residual_train.py": (
        ROOT / "edge_residual_train.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/official_edge_oof.py": (
        ROOT / "official_edge_oof.py"
    ).read_text(encoding="utf-8"),
    "biohub_kaggle_stage2/official_graph_baseline.py": (
        ROOT / "official_graph_baseline.py"
    ).read_text(encoding="utf-8"),
    "biohub_tracking/__init__.py": "",
    "biohub_tracking/metrics.py": (
        METRICS_ROOT / "metrics.py"
    ).read_text(encoding="utf-8"),
    "biohub_tracking/division_metrics.py": (
        METRICS_ROOT / "division_metrics.py"
    ).read_text(encoding="utf-8"),
}


def _code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


def _markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def _package_cell() -> str:
    entries = ",\n".join(
        f"    {relative!r}: {source!r}"
        for relative, source in PACKAGE_FILES.items()
    )
    return f"""
from pathlib import Path
import sys

SOURCE_ROOT = Path("/kaggle/working/biohub_edge_residual_source")
PACKAGE_FILES = {{
{entries}
}}
for relative, source in PACKAGE_FILES.items():
    path = SOURCE_ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
if str(SOURCE_ROOT) not in sys.path:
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
            "biohub_edge_residual": {
                "schema": "v40_edge_residual_oof_v1",
                "private": True,
                "sequence_held_out": True,
                "division_head_enabled": False,
                "ppo_export_requires_official_oof_gate": True,
            },
        }
    )
    notebook.cells = [
        _markdown(
            """
# Biohub V40 Edge Residual BC: sequence-held-out OOF

This private run builds an exact-node candidate cache directly from the final
V40 graph, derives GT-only KEEP/SWAP/DROP/GAP/DIVISION oracle edits, trains only
the Edge KEEP/SWAP/DROP head, and gates later PPO initialization on official
whole-sequence OOF metrics. Division and GAP remain disabled in the policy.
"""
        ),
        _code(
            """
from pathlib import Path
import importlib.metadata
import importlib.util
import subprocess
import sys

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

from biohub_kaggle_stage2.edge_residual_train import (
    EdgeResidualTrainingConfig,
    load_v40_graph_csvs,
    train_edge_residual_oof_records,
)
from biohub_kaggle_stage2.v40_native_cache import build_v40_native_cache_set

def find_v40_train_csvs() -> list[Path]:
    paths = []
    for path in Path("/kaggle/input").rglob("submission.csv"):
        lowered = str(path).lower()
        if "v40-train-graph" in lowered:
            paths.append(path)
    if len(paths) != 2:
        raise FileNotFoundError(
            f"Expected two V40 train graph CSVs, found {paths}"
        )
    return sorted(paths)

V40_CSVS = find_v40_train_csvs()
COMPETITION_ROOT = Path(
    "/kaggle/input/competitions/biohub-cell-tracking-during-development"
)
OUTPUT_DIR = Path("/kaggle/working/biohub_v40_edge_residual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("V40 CSVs:", V40_CSVS)
print("Competition root:", COMPETITION_ROOT)

training_config = EdgeResidualTrainingConfig(
    epochs=8,
    patience=3,
    minimum_overlay_node_fraction=0.99,
    minimum_overlay_edge_fraction=0.95,
    minimum_overlay_safe_source_fraction=0.99,
)
graphs = load_v40_graph_csvs(V40_CSVS)
if len(graphs) != 199:
    raise RuntimeError(f"Expected 199 V40 train graphs, found {len(graphs)}")
embryo_graph_counts = {
    embryo: sum(
        sample_id == embryo or sample_id.startswith(embryo + "_")
        for sample_id in graphs
    )
    for embryo in ("44b6", "6bba")
}
if embryo_graph_counts != {"44b6": 71, "6bba": 128}:
    raise RuntimeError(f"Unexpected V40 embryo coverage: {embryo_graph_counts}")
native_records, native_audits = build_v40_native_cache_set(
    graphs,
    ground_truth_root=COMPETITION_ROOT / "train",
    output_dir=OUTPUT_DIR / "residual_caches",
)
oof_summary = train_edge_residual_oof_records(
    native_records,
    OUTPUT_DIR,
    config=training_config,
    overlay_audits=native_audits,
)
print(json.dumps({
    "records": oof_summary["records"],
    "embryos": oof_summary["embryos"],
    "sequence_oof_sha256": oof_summary["sequence_oof_sha256"],
}, indent=2))
"""
        ),
        _code(
            """
from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.edge_residual_train import (
    load_v40_graph_csvs,
)
from biohub_kaggle_stage2.official_edge_oof import (
    evaluate_fold_official,
    write_official_oof_report,
)
from biohub_kaggle_stage2.sequence_oof import (
    build_leave_one_embryo_out_folds,
)

residual_records = discover_cache_records(
    OUTPUT_DIR / "residual_caches",
    split="train",
)
graphs = load_v40_graph_csvs(V40_CSVS)
folds = build_leave_one_embryo_out_folds(residual_records)
by_sample = {record.sample_id: record for record in residual_records}
official_results = []
for fold in folds:
    checkpoint = OUTPUT_DIR / f"{fold.name}_edge_residual_best.pt"
    result = evaluate_fold_official(
        [by_sample[sample] for sample in fold.validation_samples],
        graphs,
        competition_root=COMPETITION_ROOT,
        checkpoint_path=checkpoint,
    )
    result["fold_name"] = fold.name
    official_results.append(result)

report = write_official_oof_report(
    official_results,
    OUTPUT_DIR / "official_edge_oof_report.json",
)
oof_summary["official_oof_gate_pass"] = bool(report["gate"]["pass"])
oof_summary["next_required_step"] = (
    "separate all-sequence final BC training"
    if report["gate"]["pass"]
    else "stop: official Edge OOF gate failed"
)
(OUTPUT_DIR / "edge_residual_oof_summary.json").write_text(
    json.dumps(oof_summary, indent=2),
    encoding="utf-8",
)
print("Official OOF gate:", report["gate"])
print(
    "Next:",
    "run the separate all-sequence final BC notebook"
    if report["gate"]["pass"]
    else "stop before final BC/PPO initialization",
)
"""
        ),
    ]
    output = ROOT / "biohub_v40_edge_residual_oof.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
