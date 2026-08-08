from __future__ import annotations

import numpy as np

from biohub_kaggle_stage2.graph_edit_oracle import (
    GraphEditType,
    build_gap_oracle_arrays,
    derive_graph_edit_oracle,
    summarize_graph_edit_actions,
)
from biohub_kaggle_stage2.grouped_cache import EVENT_CONTINUE, EVENT_DIVIDE


def _arrays() -> dict[str, np.ndarray]:
    # Sources 0..4 have KEEP, SWAP, DROP, DIVISION and GAP actions.
    return {
        "edge_index": np.asarray(
            [
                [0, 5],
                [0, 6],
                [1, 7],
                [1, 8],
                [2, 9],
                [2, 10],
                [3, 11],
                [3, 12],
                [3, 13],
            ],
            dtype=np.int32,
        ),
        "event_label": np.asarray(
            [
                EVENT_CONTINUE,
                EVENT_CONTINUE,
                EVENT_CONTINUE,
                EVENT_DIVIDE,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
            ],
            dtype=np.int8,
        ),
        "event_known_mask": np.asarray(
            [True, True, True, True] + [False] * 11,
            dtype=bool,
        ),
        "event_child_index": np.asarray(
            [
                [5, -1],
                [8, -1],
                [9, -1],
                [12, 13],
            ]
            + [[-1, -1]] * 11,
            dtype=np.int32,
        ),
        "gap_edge_index": np.asarray([[4, 14]], dtype=np.int32),
        "gap_edge_label": np.asarray([1], dtype=np.int8),
        "gap_edge_known_mask": np.asarray([True], dtype=bool),
    }


def test_derives_all_five_edit_types_and_replays_exactly() -> None:
    arrays = _arrays()
    baseline = np.asarray(
        [
            True,   # source 0 already points to 5: KEEP
            False,
            True,   # source 1 points to 7 instead of 8: SWAP
            False,
            True,   # source 2 has correct 9 plus false 10: DROP
            True,
            True,   # source 3 has 11, needs 12+13: DIVISION
            False,
            False,
        ],
        dtype=bool,
    )
    actions = derive_graph_edit_oracle(arrays, baseline)
    by_source = {action.source_group: action for action in actions}
    assert by_source[0].action_type == GraphEditType.KEEP
    assert by_source[1].action_type == GraphEditType.SWAP
    assert by_source[1].remove_edge_indices == (2,)
    assert by_source[1].add_edge_indices == (3,)
    assert by_source[2].action_type == GraphEditType.DROP
    assert by_source[2].remove_edge_indices == (5,)
    assert by_source[3].action_type == GraphEditType.DIVISION
    assert by_source[3].remove_edge_indices == (6,)
    assert by_source[3].add_edge_indices == (7, 8)
    assert by_source[4].action_type == GraphEditType.GAP
    assert by_source[4].add_gap_edge_indices == (0,)
    assert summarize_graph_edit_actions(actions) == {
        "actions": 5,
        "keep": 1,
        "swap": 1,
        "drop": 1,
        "gap": 1,
        "division": 1,
    }


def test_rejects_baseline_mask_with_wrong_length() -> None:
    arrays = _arrays()
    try:
        derive_graph_edit_oracle(arrays, np.zeros(2, dtype=bool))
    except ValueError as error:
        assert "must align" in str(error)
    else:
        raise AssertionError("Expected a baseline mask alignment error")


def test_oracle_replay_ignores_intentionally_frozen_source() -> None:
    arrays = _arrays()
    baseline = np.asarray(
        [False, True, True, False, True, True, True, False, False],
        dtype=bool,
    )
    editable = np.ones(len(arrays["event_label"]), dtype=bool)
    editable[0] = False
    actions = derive_graph_edit_oracle(
        arrays,
        baseline,
        source_editable_mask=editable,
    )
    assert all(action.source_group != 0 for action in actions)


def test_gap_oracle_uses_unmatched_single_child_intermediate() -> None:
    arrays = {
        "group_t": np.asarray([0, 2], dtype=np.int16),
        "group_gt_id": np.asarray([10, 12], dtype=np.int64),
    }
    gap = build_gap_oracle_arrays(
        arrays,
        gt_node_ids=np.asarray([10, 11, 12]),
        gt_times=np.asarray([0, 1, 2]),
        gt_edges=np.asarray([[10, 11], [11, 12]]),
    )
    assert gap["gap_edge_index"].tolist() == [[0, 1]]
    assert gap["gap_edge_label"].tolist() == [1]
