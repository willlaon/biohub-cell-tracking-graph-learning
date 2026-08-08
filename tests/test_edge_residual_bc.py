import numpy as np
import torch

from biohub_kaggle_stage2.bc_data import CacheRecord
from biohub_kaggle_stage2.edge_residual_train import (
    EdgeResidualTrainingConfig,
    build_inner_sequence_split,
    consensus_edge_residual_decode_config,
    load_v40_graph_csvs,
)
from biohub_kaggle_stage2.edge_residual_bc import (
    EdgeResidualOutput,
    decode_edge_residual,
    edge_only_targets,
)
from biohub_kaggle_stage2.graph_edit_oracle import GraphEditType


def _arrays() -> dict[str, np.ndarray]:
    return {
        "group_t": np.asarray([0, 0, 0, 1, 1, 1, 1], dtype=np.int16),
        "edge_index": np.asarray(
            [[0, 3], [0, 4], [1, 4], [1, 5], [2, 5], [2, 6]],
            dtype=np.int32,
        ),
        "edge_label": np.asarray([0, 1, 0, 1, 1, 1], dtype=np.int8),
        "edge_known_mask": np.ones(6, dtype=bool),
        "event_label": np.asarray([0, 0, 1, -1, -1, -1, -1], dtype=np.int8),
        "event_known_mask": np.asarray(
            [True, True, True, False, False, False, False],
            dtype=bool,
        ),
        "event_child_index": np.asarray(
            [[4, -1], [5, -1], [5, 6], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
            dtype=np.int32,
        ),
    }


def test_edge_only_targets_exclude_division_sources() -> None:
    arrays = _arrays()
    baseline = np.asarray([True, False, True, False, True, True], dtype=bool)
    targets = edge_only_targets(arrays, baseline)
    assert targets.source_action_known_mask.tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert targets.source_action_target[0] == 1  # SWAP
    assert targets.source_action_target[1] == 1  # SWAP
    assert not targets.edge_known_mask[4]
    assert not targets.edge_known_mask[5]


def test_decode_preserves_division_and_enforces_single_parent() -> None:
    arrays = _arrays()
    arrays["v40_edge_selected_mask"] = np.asarray(
        [True, False, True, False, True, True],
        dtype=bool,
    )
    action_logits = torch.tensor(
        [
            [-3.0, 5.0, -3.0],
            [-3.0, 5.0, -3.0],
            [-3.0, 5.0, -3.0],  # excluded because baseline out-degree is two
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
        ]
    )
    edge_logits = torch.tensor([-5.0, 5.0, -5.0, 4.0, 6.0, 6.0])
    decoded = decode_edge_residual(
        arrays,
        EdgeResidualOutput(action_logits, edge_logits),
        edit_budget_fraction=1.0,
        edit_confidence_threshold=0.5,
    )
    selected_pairs = {
        tuple(pair)
        for pair in arrays["edge_index"][decoded.selected_edge_mask].tolist()
    }
    assert (2, 5) in selected_pairs and (2, 6) in selected_pairs
    assert (0, 4) in selected_pairs
    # Source 1 cannot claim target 4, 5, or 6 because they are occupied.
    assert not any(source == 1 for source, _ in selected_pairs)
    targets = [target for _, target in selected_pairs]
    assert len(targets) == len(set(targets))
    assert selected_pairs == {(0, 4), (2, 5), (2, 6)}


def test_decode_never_claims_target_occupied_by_hidden_v40_edge() -> None:
    arrays = _arrays()
    arrays["v40_edge_selected_mask"] = np.asarray(
        [True, False, False, False, True, True],
        dtype=bool,
    )
    arrays["v40_hidden_occupied_target_mask"] = np.asarray(
        [False, False, False, False, True, False, False],
        dtype=bool,
    )
    action_logits = torch.tensor(
        [
            [-3.0, 5.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
        ]
    )
    edge_logits = torch.tensor([-5.0, 9.0, -5.0, -5.0, 5.0, 5.0])
    decoded = decode_edge_residual(
        arrays,
        EdgeResidualOutput(action_logits, edge_logits),
        edit_budget_fraction=1.0,
        edit_confidence_threshold=0.5,
    )
    selected_pairs = {
        tuple(pair)
        for pair in arrays["edge_index"][decoded.selected_edge_mask].tolist()
    }
    assert (0, 4) not in selected_pairs


def test_edge_stage_freezes_and_preserves_inherited_overfull_source() -> None:
    arrays = {
        "group_t": np.asarray([0, 0, 1, 1, 1, 1, 1], dtype=np.int16),
        "edge_index": np.asarray(
            [[0, 2], [0, 3], [0, 4], [1, 5], [1, 6]],
            dtype=np.int32,
        ),
        "edge_label": np.asarray([1, 0, 0, 0, 1], dtype=np.int8),
        "edge_known_mask": np.ones(5, dtype=bool),
        "event_label": np.asarray([0, 0, -1, -1, -1, -1, -1], dtype=np.int8),
        "event_known_mask": np.asarray(
            [True, True, False, False, False, False, False],
            dtype=bool,
        ),
        "event_child_index": np.asarray(
            [[2, -1], [6, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
            dtype=np.int32,
        ),
        "v40_edge_selected_mask": np.asarray(
            [True, True, True, True, False],
            dtype=bool,
        ),
    }
    targets = edge_only_targets(
        arrays,
        arrays["v40_edge_selected_mask"],
    )
    assert not targets.source_action_known_mask[0]

    action_logits = torch.tensor(
        [
            [-3.0, 5.0, -3.0],
            [-3.0, 5.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
            [5.0, -3.0, -3.0],
        ]
    )
    decoded = decode_edge_residual(
        arrays,
        EdgeResidualOutput(
            action_logits,
            torch.tensor([1.0, 1.0, 1.0, -5.0, 5.0]),
        ),
        edit_budget_fraction=1.0,
        edit_confidence_threshold=0.5,
    )
    selected_pairs = {
        tuple(pair)
        for pair in arrays["edge_index"][decoded.selected_edge_mask].tolist()
    }
    assert {(0, 2), (0, 3), (0, 4)} <= selected_pairs
    assert (1, 6) in selected_pairs


def test_v40_csv_loader_preserves_dataset_local_node_ids(tmp_path) -> None:
    path = tmp_path / "submission.csv"
    path.write_text(
        "\n".join(
            [
                "id,dataset,row_type,node_id,t,z,y,x,source_id,target_id",
                "0,44b6_a,node,0,0,1,2,3,-1,-1",
                "1,44b6_a,node,1,1,1,3,3,-1,-1",
                "2,44b6_a,edge,-1,-1,-1,-1,-1,0,1",
                "3,6bba_a,node,0,0,4,5,6,-1,-1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    graphs = load_v40_graph_csvs([path])
    assert sorted(graphs) == ["44b6_a", "6bba_a"]
    assert graphs["44b6_a"].edges.tolist() == [[0, 1]]
    assert graphs["6bba_a"].node_ids.tolist() == [0]


def test_nested_inner_split_is_deterministic_and_sequence_disjoint(tmp_path) -> None:
    records = [
        CacheRecord(tmp_path / f"44b6_{index}.npz", f"44b6_{index}", "44b6", "train")
        for index in range(20)
    ]
    config = EdgeResidualTrainingConfig(inner_selection_fraction=0.2)
    fit_a, selection_a = build_inner_sequence_split(records, config)
    fit_b, selection_b = build_inner_sequence_split(list(reversed(records)), config)
    assert [record.sample_id for record in fit_a] == [
        record.sample_id for record in fit_b
    ]
    assert [record.sample_id for record in selection_a] == [
        record.sample_id for record in selection_b
    ]
    assert len(selection_a) == 4
    assert not (
        {record.sample_id for record in fit_a}
        & {record.sample_id for record in selection_a}
    )


def test_decode_consensus_uses_conservative_tie_breaks() -> None:
    result = consensus_edge_residual_decode_config(
        [
            {
                "selected_decode_config": {
                    "edit_budget_fraction": 0.05,
                    "edit_confidence_threshold": 0.55,
                    "edge_probability_threshold": 0.45,
                }
            },
            {
                "selected_decode_config": {
                    "edit_budget_fraction": 0.01,
                    "edit_confidence_threshold": 0.75,
                    "edge_probability_threshold": 0.55,
                }
            },
        ]
    )
    assert result["edit_budget_fraction"] == 0.01
    assert result["edit_confidence_threshold"] == 0.75
    assert result["edge_probability_threshold"] == 0.55
    assert result["outer_validation_used"] is False
