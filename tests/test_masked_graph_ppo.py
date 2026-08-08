import numpy as np
import pytest
import torch

from biohub_kaggle_stage2.bc_data import CacheRecord
from biohub_kaggle_stage2.edge_residual_bc import EdgeResidualOutput
from biohub_kaggle_stage2.graph_edit_oracle import GraphEditType
from biohub_kaggle_stage2.masked_graph_ppo import (
    MaskedGraphEditEnv,
    PPOOption,
    uncertain_source_queue,
)
from biohub_kaggle_stage2.masked_graph_ppo_train import (
    direct_v40_curriculum_source_mask,
    train_masked_graph_ppo,
)


def _arrays() -> dict[str, np.ndarray]:
    return {
        "group_t": np.asarray([0, 0, 0, 1, 1, 1, 1], dtype=np.int16),
        "edge_index": np.asarray(
            [[0, 3], [0, 4], [1, 4], [1, 5], [2, 5], [2, 6]],
            dtype=np.int32,
        ),
        "edge_label": np.asarray([0, 1, 0, 1, 1, 1], dtype=np.int8),
        "edge_known_mask": np.ones(6, dtype=bool),
        "v40_edge_selected_mask": np.asarray(
            [True, False, False, False, True, True],
            dtype=bool,
        ),
        "v40_node_present_mask": np.ones(7, dtype=bool),
        "v40_source_editable_mask": np.ones(7, dtype=bool),
    }


def test_uncertainty_queue_masks_division_source_and_respects_budget() -> None:
    arrays = _arrays()
    output = EdgeResidualOutput(
        action_logits=torch.zeros((7, 3)),
        edge_logits=torch.zeros(6),
    )
    queue = uncertain_source_queue(
        arrays,
        output,
        budget_fraction=1.0,
        minimum_normalized_entropy=0.0,
    )
    # Source 1 has no V40 edge. It would require a GAP/add-edge action, which
    # remains hard-masked during the Edge-only PPO stage.
    assert queue.tolist() == [0]
    assert 1 not in queue.tolist()
    assert 2 not in queue.tolist()


def test_direct_v40_curriculum_balances_all_actions_with_keep_controls() -> None:
    target = np.asarray([0, 0, 1, 0, 2, -1], dtype=np.int64)
    known = np.asarray([True, True, True, True, True, False])
    mask, summary = direct_v40_curriculum_source_mask(
        target,
        known,
        keep_control_ratio=1.0,
        rng=np.random.default_rng(7),
    )
    assert mask[2]
    assert mask[4]
    assert not mask[5]
    assert int(np.sum(mask & (target == 0))) == 2
    assert summary == {
        "actionable_sources": 2,
        "keep_control_sources": 2,
        "eligible_sources": 4,
    }


def test_environment_keeps_single_parent_and_scores_swap_delta() -> None:
    arrays = _arrays()
    environment = MaskedGraphEditEnv(
        arrays,
        np.asarray([0, 1]),
        edit_penalty=0.0,
    )
    options = environment.legal_options(0)
    swap = next(
        option
        for option in options
        if option == PPOOption(GraphEditType.SWAP, 1)
    )
    reward, done = environment.step(0, swap)
    assert reward > 0.5
    assert done is False

    # Target 4 is now occupied by source 0 and cannot be offered to source 1.
    second_options = environment.legal_options(1)
    assert PPOOption(GraphEditType.SWAP, 2) not in second_options
    keep = PPOOption(GraphEditType.KEEP)
    _, done = environment.step(1, keep)
    assert done is True
    targets = arrays["edge_index"][environment.selected, 1]
    assert len(targets) == len(np.unique(targets))


def test_environment_reward_uses_full_candidate_graph_baseline_constants() -> None:
    arrays = _arrays()
    arrays["ppo_reward_baseline_edge_tp"] = np.asarray(50)
    arrays["ppo_reward_baseline_edge_fp"] = np.asarray(10)
    arrays["ppo_reward_baseline_edge_fn"] = np.asarray(20)
    environment = MaskedGraphEditEnv(
        arrays,
        np.asarray([0]),
        edit_penalty=0.0,
    )
    before = environment.score()
    assert before == pytest.approx(50 / 80)
    swap = PPOOption(GraphEditType.SWAP, 1)
    reward, _ = environment.step(0, swap)
    assert environment.score() == pytest.approx(51 / 79)
    assert reward == pytest.approx(80 * ((51 / 79) - (50 / 80)))


def test_environment_does_not_mix_official_counts_with_candidate_labels() -> None:
    arrays = _arrays()
    arrays["official_v40_baseline_edge_tp"] = np.asarray(0)
    arrays["official_v40_baseline_edge_fp"] = np.asarray(0)
    arrays["official_v40_baseline_edge_fn"] = np.asarray(0)
    environment = MaskedGraphEditEnv(arrays, np.asarray([0]))
    reward, done = environment.step(0, PPOOption(GraphEditType.DROP))
    assert np.isfinite(reward)
    assert done is True


def test_environment_rejects_division_action_in_edge_stage() -> None:
    arrays = _arrays()
    environment = MaskedGraphEditEnv(arrays, np.asarray([0]))
    with pytest.raises(ValueError, match="Illegal PPO option"):
        environment.step(0, PPOOption(GraphEditType.DIVISION))


def test_atomic_swap_environment_hard_masks_drop() -> None:
    arrays = _arrays()
    environment = MaskedGraphEditEnv(
        arrays,
        np.asarray([0], dtype=np.int32),
        allow_drop=False,
    )
    options = environment.legal_options(0)
    assert PPOOption(GraphEditType.DROP) not in options
    assert PPOOption(GraphEditType.SWAP, 1) in options
    with pytest.raises(ValueError, match="Illegal PPO option"):
        environment.step(0, PPOOption(GraphEditType.DROP))


def test_environment_blocks_hidden_occupied_target() -> None:
    arrays = _arrays()
    arrays["v40_hidden_occupied_target_mask"] = np.asarray(
        [False, False, False, True, False, False, False],
        dtype=bool,
    )
    environment = MaskedGraphEditEnv(
        arrays,
        np.asarray([0], dtype=np.int32),
    )
    options = environment.legal_options(0)
    assert all(option.edge_index != 0 for option in options)


def test_ppo_training_is_blocked_before_official_bc_gate(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="gate failed"):
        train_masked_graph_ppo(
            [
                CacheRecord(
                    tmp_path / "missing.npz",
                    "44b6_a",
                    "44b6",
                    "train",
                )
            ],
            tmp_path / "missing.pt",
            {"pass": False},
            tmp_path / "ppo.pt",
        )
