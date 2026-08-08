# BioHub Cell Tracking During Development

An end-to-end research pipeline for reconstructing cell trajectories and division events from 3D time-lapse microscopy. The project was developed for the 2026 BioHub Cell Tracking During Development competition and emphasizes graph learning, uncertainty-aware refinement, and leakage-safe validation.

## Method

1. **Audit and standardize detections** — validate coordinates, time points, embryo/FOV identity, and lineage labels.
2. **Build candidate graphs** — create spatially gated temporal edges from 3D detections and cache grouped sequences.
3. **Refine uncertain regions** — apply uncertainty-grouped axial refinement and dual-seed association audits.
4. **Learn graph edits** — train behavior-cloned edge models and masked PPO policies for link, unlink, relink, and division actions.
5. **Validate without embryo leakage** — use embryo-disjoint out-of-fold evaluation with official edge and division metrics.

## Repository map

```text
biohub_kaggle_stage0/  # Data audit and ground-truth parsing
biohub_kaggle_stage1/  # Candidate construction, association, axial refinement
biohub_kaggle_stage2/  # Graph models, BC, masked PPO, OOF evaluation
notebooks/             # Representative cache and PPO experiments
tests/                 # Unit tests for invariants and evaluation logic
```

Key safeguards covered by tests include group-disjoint splits, legal action masks, graph validity after edits, coordinate/bounds preservation, and scoring parity.

## Setup and tests

```bash
python -m venv .venv
pip install -r requirements.txt
pytest -q
```

The competition dataset, trained weights, generated caches, and submission files are excluded. Notebooks therefore document the experimental workflow but require users to supply data under the competition rules.

## Skills demonstrated

3D biomedical image analysis, temporal graph construction, lineage tracking, graph neural networks, behavior cloning, reinforcement learning, cross-validation, and robust scientific software testing.

