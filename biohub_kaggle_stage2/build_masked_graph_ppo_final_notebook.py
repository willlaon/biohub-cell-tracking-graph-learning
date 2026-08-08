"""Build final all-sequence Edge Masked Graph-PPO after strict OOF passes."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from biohub_kaggle_stage2.build_masked_graph_ppo_oof_notebook import (
    PACKAGE_PATHS,
    _code,
)


ROOT = Path(__file__).resolve().parent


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

SOURCE_ROOT = Path("/kaggle/working/biohub_masked_ppo_final_source")
PACKAGE_FILES = {{
{entries}
}}
for relative, source in PACKAGE_FILES.items():
    path = SOURCE_ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
sys.path.insert(0, str(SOURCE_ROOT))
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
                "schema": "edge_ppo_all_sequences_v1",
                "private": True,
                "requires_strict_ppo_oof_gate": True,
                "division_head_enabled": False,
            },
        }
    )
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# Biohub Edge Masked Graph-PPO: final all-sequence training\n\n"
            "This run refuses to train unless both the official BC OOF gate and "
            "the strict PPO-over-BC OOF gate passed."
        ),
        _code(
            """
from pathlib import Path
import importlib.metadata
import importlib.util
import subprocess
import sys
import torch

missing = [
    name for name in ("zarr", "tracksdata", "polars")
    if importlib.util.find_spec(name) is None
]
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
"""
        ),
        _code(_package_cell()),
        _code(
            """
from pathlib import Path
import json

from biohub_kaggle_stage2.bc_data import discover_cache_records
from biohub_kaggle_stage2.masked_graph_ppo import MaskedGraphPPOConfig
from biohub_kaggle_stage2.masked_graph_ppo_train import (
    MaskedGraphPPOTrainingConfig,
    train_masked_graph_ppo,
)

bc_reports = sorted(Path("/kaggle/input").rglob("official_edge_oof_report.json"))
bc_summaries = sorted(
    Path("/kaggle/input").rglob("edge_residual_oof_summary.json")
)
ppo_reports = sorted(Path("/kaggle/input").rglob("official_ppo_oof_report.json"))
final_bc = sorted(
    Path("/kaggle/input").rglob("biohub_v40_edge_residual_all_sequences.pt")
)
if (
    len(bc_reports) != 1
    or len(bc_summaries) != 1
    or len(ppo_reports) != 1
    or len(final_bc) != 1
):
    raise FileNotFoundError(
        f"Inputs not unique: BC reports={bc_reports}, "
        f"BC summaries={bc_summaries}, PPO reports={ppo_reports}, "
        f"final BC={final_bc}"
    )
bc_gate = json.loads(bc_reports[0].read_text())["gate"]
ppo_gate = json.loads(ppo_reports[0].read_text())["gate"]
if not bool(bc_gate.get("pass", False)):
    raise RuntimeError("BC OOF gate failed")
if not bool(ppo_gate.get("pass", False)):
    raise RuntimeError("PPO OOF gate failed")

records = discover_cache_records(
    bc_summaries[0].parent / "residual_caches",
    split="train",
)
if len(records) != 199:
    raise RuntimeError(f"Expected 199 residual caches, found {len(records)}")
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
output = Path(
    "/kaggle/working/biohub_masked_graph_ppo_edge_all_sequences.pt"
)
summary = train_masked_graph_ppo(
    records,
    final_bc[0],
    bc_gate,
    output,
    config=training_config,
)
summary["strict_ppo_oof_gate"] = ppo_gate
output.with_suffix(".final.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)
print("Final PPO checkpoint:", output)
"""
        ),
    ]
    output = ROOT / "biohub_masked_graph_ppo_final.ipynb"
    nbf.write(notebook, output)
    return output


if __name__ == "__main__":
    print(build())
