from biohub_kaggle_stage2.official_ppo_oof import official_ppo_oof_gate


def test_ppo_gate_requires_every_fold_to_improve_bc() -> None:
    passed = official_ppo_oof_gate(
        [
            {
                "raw_edge_improvement": 0.002,
                "adjusted_edge_improvement": 0.001,
            },
            {
                "raw_edge_improvement": 0.001,
                "adjusted_edge_improvement": 0.0,
            },
        ]
    )
    assert passed["pass"] is True
    assert passed["division_stage_allowed"] is True

    failed = official_ppo_oof_gate(
        [
            {
                "raw_edge_improvement": 0.002,
                "adjusted_edge_improvement": 0.001,
            },
            {
                "raw_edge_improvement": 0.0,
                "adjusted_edge_improvement": 0.0,
            },
        ]
    )
    assert failed["pass"] is False
    assert failed["division_stage_allowed"] is False
