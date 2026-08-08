from __future__ import annotations

import tempfile
import unittest
import os
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import zarr

from biohub_kaggle_stage0.stage0_core import (
    GroundTruthGraph,
    assign_embryo_folds,
    build_geometric_candidates,
    discover_samples,
    embryo_id_from_sample,
    graph_statistics,
    known_adjacent_edges,
    read_ground_truth,
    read_image_metadata,
)


def write_array(group, path: str, values: np.ndarray) -> None:
    parent = group
    parts = path.split("/")
    for part in parts[:-1]:
        parent = parent.require_group(part)
    parent.create_array(parts[-1], data=np.asarray(values))


def write_synthetic_sample(train: Path, sample_id: str, offset: int = 0) -> None:
    image_path = train / f"{sample_id}.zarr"
    image_root = zarr.open_group(str(image_path), mode="w", zarr_format=3)
    image_root.create_array(
        "0",
        shape=(3, 4, 5, 6),
        chunks=(1, 4, 5, 6),
        dtype="uint16",
        fill_value=0,
    )

    gt_path = train / f"{sample_id}.geff"
    gt_root = zarr.open_group(str(gt_path), mode="w", zarr_format=3)
    gt_root.attrs["estimated_number_of_nodes"] = 8
    write_array(gt_root, "nodes/ids", np.asarray([10, 11, 12]) + offset)
    write_array(gt_root, "nodes/props/t/values", np.asarray([0, 1, 1]))
    write_array(gt_root, "nodes/props/z/values", np.asarray([1, 1, 1]))
    write_array(gt_root, "nodes/props/y/values", np.asarray([2, 3, 4]))
    write_array(gt_root, "nodes/props/x/values", np.asarray([3, 3, 3]))
    write_array(
        gt_root,
        "edges/ids",
        np.asarray([[10, 11], [10, 12]]) + offset,
    )


class Stage0CoreTest(unittest.TestCase):
    def test_embryo_prefix(self) -> None:
        self.assertEqual(embryo_id_from_sample("44b6_0113de3b"), "44b6")
        self.assertEqual(
            embryo_id_from_sample("44b6_0049_0438_1330_1273"), "44b6"
        )

    def test_zarr_and_geff_readers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            train = Path(directory) / "train"
            train.mkdir()
            write_synthetic_sample(train, "44b6_demo")
            image_path = train / "44b6_demo.zarr"
            gt_path = train / "44b6_demo.geff"

            records = discover_samples(directory)
            self.assertEqual(len(records), 1)
            self.assertEqual(read_image_metadata(image_path)["T"], 3)

            graph = read_ground_truth(gt_path)
            self.assertEqual(graph.edges.shape, (2, 2))
            stats = graph_statistics(graph)
            self.assertEqual(stats["gt_divisions"], 1)
            self.assertAlmostEqual(stats["labeled_node_fraction"], 3 / 8)

    def test_group_folds_have_no_embryo_leakage(self) -> None:
        manifest = pd.DataFrame(
            {
                "sample_id": ["a_1", "a_2", "b_1", "c_1", "d_1"],
                "embryo_id": ["a", "a", "b", "c", "d"],
                "gt_nodes": [10, 20, 15, 5, 12],
                "audit_error": ["", "", "", "", ""],
            }
        )
        folded = assign_embryo_folds(manifest, n_splits=3, seed=7)
        self.assertEqual(folded.groupby("embryo_id")["fold"].nunique().max(), 1)
        self.assertEqual(folded.loc[folded.embryo_id == "a", "fold"].nunique(), 1)

    def test_failed_audit_is_not_assigned_to_training(self) -> None:
        manifest = pd.DataFrame(
            {
                "sample_id": ["a_1", "b_1", "bad_1"],
                "embryo_id": ["a", "b", "bad"],
                "gt_nodes": [10, 20, np.nan],
                "audit_error": ["", "", "broken metadata"],
            }
        )
        folded = assign_embryo_folds(manifest, n_splits=2, seed=7)
        failed = folded.loc[folded.sample_id == "bad_1"].iloc[0]
        self.assertTrue(pd.isna(failed["fold"]))
        self.assertEqual(failed["split_role"], "audit_failed")

    def test_geometric_candidates_cover_division_inside_radius(self) -> None:
        graph = GroundTruthGraph(
            node_ids=np.asarray([1, 2, 3, 4]),
            times=np.asarray([0, 1, 1, 1]),
            coordinates_zyx=np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 2.0],
                    [0.0, 100.0, 100.0],
                ]
            ),
            edges=np.asarray([[1, 2], [1, 3]]),
            estimated_number_of_nodes=4.0,
        )
        candidates = build_geometric_candidates(graph, radius_um=2.0, topk=2)
        self.assertTrue(known_adjacent_edges(graph).issubset(candidates))
        self.assertNotIn((1, 4), candidates)

    def test_generated_notebook_runs_end_to_end_on_synthetic_data(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        notebook_path = project_root / "biohub_stage0_data_audit.ipynb"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "competition"
            train = root / "train"
            output = Path(directory) / "outputs"
            train.mkdir(parents=True)
            write_synthetic_sample(train, "44b6_demo", offset=0)
            write_synthetic_sample(train, "6bba_demo", offset=100)

            old_root = os.environ.get("BIOHUB_COMPETITION_ROOT")
            old_output = os.environ.get("BIOHUB_STAGE0_OUTPUT_DIR")
            os.environ["BIOHUB_COMPETITION_ROOT"] = str(root)
            os.environ["BIOHUB_STAGE0_OUTPUT_DIR"] = str(output)
            try:
                notebook = nbformat.read(notebook_path, as_version=4)
                namespace = {"display": lambda *args, **kwargs: None}
                for index, cell in enumerate(notebook.cells):
                    if cell.cell_type == "code":
                        exec(compile(cell.source, f"notebook-cell-{index}", "exec"), namespace)
            finally:
                if old_root is None:
                    os.environ.pop("BIOHUB_COMPETITION_ROOT", None)
                else:
                    os.environ["BIOHUB_COMPETITION_ROOT"] = old_root
                if old_output is None:
                    os.environ.pop("BIOHUB_STAGE0_OUTPUT_DIR", None)
                else:
                    os.environ["BIOHUB_STAGE0_OUTPUT_DIR"] = old_output

            expected = {
                "sample_manifest.csv",
                "fold_summary.csv",
                "dataset_summary.csv",
                "geometry_coverage.csv",
                "stage0_summary.json",
            }
            self.assertTrue(expected.issubset({path.name for path in output.iterdir()}))


if __name__ == "__main__":
    unittest.main()
