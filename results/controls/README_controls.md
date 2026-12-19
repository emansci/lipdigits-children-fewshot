# Control experiments E1 to E4

Result files of the control experiments described in Sections 4.5 and 6.6 of the paper
"Few-Shot Speaker Adaptation for Lip-Based Arabic Digit Recognition in Children".
These are new files. Nothing in `results/seed0`, `results/seed1`, `results/seed2` or `results/tables` was changed.

## Contents

| Folder | Written by | Seed |
|---|---|---|
| `results_controls`, `results_controls_seed1`, `results_controls_seed2` | `code/lipdigits_label_controls.py` (E1 to E3) | 0, 1, 2 |
| `results_controls_e4`, `results_controls_e4_seed1`, `results_controls_e4_seed2` | `code/lipdigits_label_controls_e4.py` (E4) | 0, 1, 2 |
| `tables_controls` | `code/paper2_controls_stats.py` and `code/paper2_e4_stats.py` | all three seeds |

Each `results_long.csv` has one row per child, k, support draw, method and camera condition
(columns: child, fold, k, draw, method, cond, n_sup, n_test, acc, age).
`cond` is `both>both` for the main comparisons and `front>front`, `side>side` (side = oblique camera),
`front>side`, `side>front` for the camera conditions of E3.

## Reproducing the tables

From the repository root:

    python code/paper2_controls_stats.py results/controls
    python code/paper2_e4_stats.py results/controls

Both need numpy, pandas and scipy. They write `tables_controls/controls_mean_sd.csv`, `controls_paired.csv`,
`e4_mean_sd.csv` and `e4_paired.csv`. The tables shipped here are the output of these two scripts on these files.

## Notes

- The control experiments were designed after the main results were known (E4 after E1 to E3). They are post hoc.
- `lora` in these files comes from a new run. Its random start is not stored with the trained networks, so it is not identical
  to `lora` in `results/seed0` to `results/seed2` (child means 80.5, 81.6 and 82.0 against 80.8, 81.7 and 82.1 at k = 1, 2, 3).
  `base`, `support_norm` and `bn` reproduce the main run to within 0.02 points per child and draw on average.
- `bn`, `bn_ent` and `bn_norm` were run on the first 10 support draws; the other methods on 20.
- The trained networks (checkpoints) and the video data are not part of this repository.
