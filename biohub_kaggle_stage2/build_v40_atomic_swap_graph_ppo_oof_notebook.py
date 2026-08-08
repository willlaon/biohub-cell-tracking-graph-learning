"""Build strict OOF for the V40 atomic KEEP/SWAP Graph-PPO branch."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from biohub_kaggle_stage2.build_masked_graph_ppo_oof_notebook import (
    ROOT,
    _code,
    _package_cell,
)


def build() -> Path:
    notebook = nbf.v4.new_notebook(
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "biohub_v40_atomic_swap_graph_ppo": {
                "schema": "v40_atomic_swap_graph_ppo_strict_oof_v1",
                "private": True,
                "sequence_held_out": True,
                "initialization": "neutral_v40",
                "bc_checkpoint_used": False,
                "legal_actions": ["KEEP", "SWAP"],
                "drop_enabled": False,
                "gap_enabled": False,
                "division_enabled": False,
                "minimum_edit_logit_advantage": 0.5,
                "training_curriculum": "actionable_plus_sampled_keep_controls",
                "checkpoint_selection": "training_rollouts_only",
                "outer_validation_used_for_model_selection": False,
            },
        }
    )
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Biohub V40 Atomic-SWAP Graph-PPO OOF\n\n"
            "This new action formulation removes the DROP shortcut observed in "
            "direct PPO V2. Every non-KEEP action must atomically replace the "
            "current V40 edge with one legal alternative. The actor starts from "
            "exact V40 without BC weights; GAP and Division remain masked."
        ),
        _code(
            """
from pathlib import Path
import importlib.metadata
import importlib.util
import subprocess
import sys
import torch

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
import math

from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.edge_residual_train import load_v40_graph_csvs
from biohub_kaggle_stage2.masked_graph_ppo import (
    MaskedGraphPPOConfig,
    load_masked_graph_ppo_checkpoint,
)
from biohub_kaggle_stage2.masked_graph_ppo_train import (
    MaskedGraphPPOTrainingConfig,
    train_v40_direct_masked_graph_ppo_oof_records,
)
from biohub_kaggle_stage2.official_ppo_oof import (
    evaluate_fold_v40_direct_ppo_official,
    write_official_v40_direct_ppo_oof_report,
)
from biohub_kaggle_stage2.sequence_oof import build_leave_one_embryo_out_folds

cache_files = sorted(Path("/kaggle/input").rglob("residual_caches/*.npz"))
cache_dirs = sorted({path.parent for path in cache_files})
if len(cache_files) != 199 or len(cache_dirs) != 1:
    raise RuntimeError(
        f"Expected one complete 199-cache dataset, found "
        f"files={len(cache_files)}, roots={cache_dirs}"
    )
records = discover_cache_records(cache_dirs[0], split="train")
counts = {}
for record in records:
    counts[record.embryo_id] = counts.get(record.embryo_id, 0) + 1
if len(records) != 199 or counts != {"44b6": 71, "6bba": 128}:
    raise RuntimeError(f"Unexpected cache coverage: records={len(records)}, {counts}")

v40_csvs = sorted(
    path for path in Path("/kaggle/input").rglob("submission.csv")
    if "v40-train-graph" in str(path).lower()
)
if len(v40_csvs) != 2:
    raise FileNotFoundError(f"Expected two V40 train CSVs, found {v40_csvs}")
graphs = load_v40_graph_csvs(v40_csvs)
if len(graphs) != 199 or set(graphs) != {record.sample_id for record in records}:
    raise RuntimeError("V40 graph coverage does not match the 199 training caches")

ppo_config = MaskedGraphPPOConfig(
    uncertainty_budget_fraction=0.02,
    minimum_normalized_entropy=0.35,
    queue_priority_mode="v40_margin",
    edit_penalty=0.002,
    entropy_weight=0.005,
    rollout_queue_noise=0.02,
    allow_drop=False,
    minimum_edit_logit_advantage=0.5,
)
training_config = MaskedGraphPPOTrainingConfig(
    epochs=6,
    learning_rate=3e-5,
    weight_decay=1e-4,
    ppo_updates_per_rollout=2,
    direct_v40_actionable_curriculum=True,
    direct_v40_keep_control_ratio=1.0,
    select_best_training_epoch=True,
    ppo=ppo_config,
)
OUTPUT_DIR = Path("/kaggle/working/biohub_v40_atomic_swap_graph_ppo_oof")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
training_rows = train_v40_direct_masked_graph_ppo_oof_records(
    records,
    OUTPUT_DIR,
    config=training_config,
)

for row in training_rows:
    checkpoint = Path(row["ppo_checkpoint"])
    policy, payload = load_masked_graph_ppo_checkpoint(checkpoint, device="cpu")
    if payload["schema"] != "biohub_v40_direct_masked_graph_ppo_edge_v1":
        raise RuntimeError(f"Wrong PPO schema: {checkpoint}")
    if payload["initialization"]["mode"] != "neutral_v40":
        raise RuntimeError(f"Wrong initialization: {checkpoint}")
    if payload["source_bc_checkpoint"] is not None:
        raise RuntimeError(f"BC checkpoint leakage: {checkpoint}")
    if payload["training_protocol"] != "v40_direct_atomic_swap_curriculum_v1":
        raise RuntimeError(f"Wrong atomic-SWAP protocol: {checkpoint}")
    if payload["legal_action_space"] != ["KEEP", "SWAP"]:
        raise RuntimeError(f"DROP was not hard-masked: {checkpoint}")
    selection = payload["checkpoint_selection"]
    if selection["scope"] != "training_rollouts_only":
        raise RuntimeError(f"Wrong checkpoint-selection scope: {checkpoint}")
    if bool(selection["outer_validation_used"]):
        raise RuntimeError(f"Outer validation leakage: {checkpoint}")
    if bool(payload["outer_validation_used_for_model_selection"]):
        raise RuntimeError(f"Outer validation leakage: {checkpoint}")
    if payload["training_config"]["ppo"]["allow_drop"] is not False:
        raise RuntimeError(f"DROP enabled in PPO config: {checkpoint}")
    if not payload["history"] or not all(
        math.isfinite(float(epoch["loss"]))
        and math.isfinite(float(epoch["reward"]))
        and int(epoch["curriculum_actionable_sources"]) > 0
        and int(epoch["drop_actions"]) == 0
        for epoch in payload["history"]
    ):
        raise RuntimeError(f"Invalid atomic-SWAP history: {checkpoint}")
    del policy
print("Atomic-SWAP fold checkpoints strictly loaded:", len(training_rows))

(OUTPUT_DIR / "v40_atomic_swap_ppo_oof_training.json").write_text(
    json.dumps(
        {
            "schema": "biohub_v40_atomic_swap_ppo_oof_training_v1",
            "folds": training_rows,
            "outer_validation_used_for_model_selection": False,
            "legal_actions": ["KEEP", "SWAP"],
        },
        indent=2,
    ),
    encoding="utf-8",
)
"""
        ),
        _code(
            """
folds = build_leave_one_embryo_out_folds(records)
by_sample = {record.sample_id: record for record in records}
official_rows = []
for fold in folds:
    result = evaluate_fold_v40_direct_ppo_official(
        [by_sample[sample] for sample in fold.validation_samples],
        graphs,
        competition_root=(
            "/kaggle/input/competitions/"
            "biohub-cell-tracking-during-development"
        ),
        ppo_checkpoint_path=(
            OUTPUT_DIR / f"{fold.name}_v40_direct_masked_graph_ppo.pt"
        ),
        ppo_config=ppo_config,
    )
    if int(result["actions"]["drop_sources"]) != 0:
        raise RuntimeError(f"Atomic-SWAP decode produced DROP: {fold.name}")
    result["fold_name"] = fold.name
    official_rows.append(result)
    (OUTPUT_DIR / f"{fold.name}_official_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

report = write_official_v40_direct_ppo_oof_report(
    official_rows,
    OUTPUT_DIR / "official_v40_atomic_swap_ppo_oof_report.json",
)
print(json.dumps(report["gate"], indent=2))
if report["gate"]["pass"]:
    print("Atomic-SWAP PPO OOF passed; a separate final run may be built.")
else:
    print("Atomic-SWAP PPO OOF failed; final training remains blocked.")
"""
        ),
    ]
    output = ROOT / "biohub_v40_atomic_swap_graph_ppo_oof.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
