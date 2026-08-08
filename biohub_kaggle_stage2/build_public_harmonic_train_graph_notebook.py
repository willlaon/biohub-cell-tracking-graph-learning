"""Build private train-graph exporters from the public harmonic baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_NOTEBOOK = (
    ROOT
    / "work"
    / "reference-no-hack-3rd"
    / "no-hack-biohub-cell-another-approch-3rd.ipynb"
)
TRAIN_DIR = (
    "/kaggle/input/competitions/"
    "biohub-cell-tracking-during-development/train"
)


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return text.replace(old, new, 1)


def build(embryo_id: str) -> Path:
    if embryo_id not in {"44b6", "6bba"}:
        raise ValueError("embryo_id must be 44b6 or 6bba")
    if not PUBLIC_NOTEBOOK.is_file():
        raise FileNotFoundError(
            "Pull the public Kaggle notebook before building the private "
            f"train exporter: {PUBLIC_NOTEBOOK}"
        )

    notebook = json.loads(PUBLIC_NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [
        cell for cell in notebook["cells"] if cell.get("cell_type") == "code"
    ]
    preset_cells = [
        cell
        for cell in code_cells
        if "BIOHUB_PRESET = " in "".join(cell.get("source", []))
    ]
    inference_cells = [
        cell
        for cell in code_cells
        if "def list_test_stems()" in "".join(cell.get("source", []))
    ]
    output_cells = [
        cell
        for cell in code_cells
        if "total_edges = 0" in "".join(cell.get("source", []))
    ]
    if (
        len(preset_cells) != 1
        or len(inference_cells) != 1
        or len(output_cells) != 1
    ):
        raise RuntimeError(
            "Expected exactly one preset, inference, and output cell, found "
            f"{len(preset_cells)}/{len(inference_cells)}/{len(output_cells)}"
        )

    preset = "".join(preset_cells[0]["source"])
    preset = _replace_once(
        preset,
        "import os\n",
        (
            "import os\n"
            f'os.environ["BIOHUB_TEST_DIR"] = "{TRAIN_DIR}"\n'
            f'os.environ["BIOHUB_TRAIN_EMBRYO"] = "{embryo_id}"\n'
        ),
        "train environment",
    )
    preset_cells[0]["source"] = preset.splitlines(keepends=True)

    inference = "".join(inference_cells[0]["source"])
    old = """    stems = sorted(path.name[:-5] for path in TEST_DIR.iterdir() if path.name.endswith(".zarr"))
    if not stems:
        raise FileNotFoundError(f"No test .zarr files found in {TEST_DIR}")
    return stems
"""
    new = """    stems = sorted(path.name[:-5] for path in TEST_DIR.iterdir() if path.name.endswith(".zarr"))
    embryo_filter = os.environ.get("BIOHUB_TRAIN_EMBRYO", "").strip()
    if embryo_filter:
        stems = [
            stem for stem in stems
            if stem == embryo_filter or stem.startswith(embryo_filter + "_")
        ]
    if not stems:
        raise FileNotFoundError(
            f"No filtered train .zarr files found in {TEST_DIR}; "
            f"embryo={embryo_filter!r}"
        )
    return stems
"""
    inference = _replace_once(inference, old, new, "embryo stem filter")
    inference = _replace_once(
        inference,
        'print(f"Found {len(test_stems)} test videos")',
        'print(f"Found {len(test_stems)} complete train FOV sequences")',
        "train progress label",
    )
    inference_cells[0]["source"] = inference.splitlines(keepends=True)

    output_source = "".join(output_cells[0]["source"])
    output_source = _replace_once(
        output_source,
        """total_edges = 0

with SUBMISSION_PATH.open("w", newline="") as f:
""",
        """total_edges = 0

def _output_dataset_shape(dataset: str) -> tuple[int, int, int, int]:
    zarr_root = TEST_DIR / f"{dataset}.zarr"
    for path in (zarr_root / "0" / "zarr.json", zarr_root / "0" / ".zarray"):
        if not path.is_file():
            continue
        shape = json.loads(path.read_text()).get("shape")
        if shape is not None and len(shape) == 4:
            return tuple(int(value) for value in shape)
    raise RuntimeError(f"Could not read image shape for {dataset}")

with SUBMISSION_PATH.open("w", newline="") as f:
""",
        "output shape helper",
    )
    output_source = _replace_once(
        output_source,
        """        dataset = geff_path.stem
        seen_datasets.add(dataset)
        graph = graph_from_geff(geff_path)
""",
        """        dataset = geff_path.stem
        seen_datasets.add(dataset)
        _T, _Z, _Y, _X = _output_dataset_shape(dataset)
        graph = graph_from_geff(geff_path)
""",
        "output shape lookup",
    )
    output_source = _replace_once(
        output_source,
        """                "t": int(node["t"]),
                "z": max(0, int(round(float(node["z"])))),
                "y": max(0, int(round(float(node["y"])))),
                "x": max(0, int(round(float(node["x"])))),
""",
        """                "t": min(max(0, int(node["t"])), _T - 1),
                "z": min(max(0, int(round(float(node["z"])))), _Z - 1),
                "y": min(max(0, int(round(float(node["y"])))), _Y - 1),
                "x": min(max(0, int(round(float(node["x"])))), _X - 1),
""",
        "bounded output coordinates",
    )
    output_source = _replace_once(
        output_source,
        """    added: list[dict[str, object]] = []
    used_targets: set[int] = set()
""",
        """    added: list[dict[str, object]] = []
    used_targets: set[int] = set()
    used_sources: set[int] = set()
""",
        "safe division source guard state",
    )
    output_source = _replace_once(
        output_source,
        """            if candidate_id in used_targets or candidate_id in incoming:
                continue
""",
        """            if (
                source_id in used_sources
                or candidate_id in used_targets
                or candidate_id in incoming
            ):
                continue
""",
        "safe division source guard",
    )
    output_source = _replace_once(
        output_source,
        """            used_targets.add(candidate_id)
            added_this_frame += 1
""",
        """            used_targets.add(candidate_id)
            used_sources.add(source_id)
            added_this_frame += 1
""",
        "safe division source guard update",
    )
    output_cells[0]["source"] = output_source.splitlines(keepends=True)

    for cell in notebook["cells"]:
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    notebook.get("metadata", {}).pop("papermill", None)
    notebook.setdefault("metadata", {})["harmonic_train_graph"] = {
        "schema": "public_harmonic_bidirectional_train_graph_v1",
        "source": "yusuketogashi/no-hack-biohub-cell-another-approch-3rd",
        "embryo_id": embryo_id,
        "split_unit": "complete_fov_sequence",
        "uses_ground_truth": False,
        "detection_fusion": "harmonic_probability",
        "bidirectional_primary_weight": 0.20,
        "output": "submission.csv",
        "private_export": True,
        "bounds_clipped_to_image": True,
    }

    output = ROOT / "biohub_submission_notebooks" / (
        f"Biohub_Public_Harmonic_Train_Graph_{embryo_id}.ipynb"
    )
    output.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embryo", choices=("44b6", "6bba"), required=True)
    args = parser.parse_args()
    print(build(args.embryo))
