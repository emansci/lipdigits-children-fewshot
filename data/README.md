# Data file: `lipdigits_crops_v3.npz`

Size: 254,501,425 bytes (about 243 MiB). **Not stored in git** (it is larger than GitHub's 100 MB file limit and
`*.npz` is ignored in `.gitignore`). It is distributed through a Zenodo record with restricted access (see
`DATA_NOTICE.md`); after access is granted, download it and place it in this folder or next to the scripts.

SHA-256: `2a808b10889211eb87a06b689de7226b2261e232190e3d0e6c0ec9085456ea03`

Request access: https://doi.org/10.5281/zenodo.25298452 (the description and metadata are public; the file is
released on request to researchers who accept the terms in `DATA_NOTICE.md`; licence CC BY-NC 4.0).

Read it with `numpy.load(path)` (no pickle needed). Arrays, N = 1853 clips:

| Key | Shape and type | Meaning |
|---|---|---|
| `X` | (N, 2, 24, 64, 64) uint8 | Grey mouth crops. Axis 1: 0 = front camera, 1 = oblique camera. 24 frames per clip (resampled in time), 64 x 64 pixels. |
| `sample_id` | (N,) str | Clip id, e.g. `C03_T05_d7_1`: child C03, attempt T05, digit 7, first utterance of that digit. |
| `child` | (N,) str | Child code, C01 to C31. |
| `digit` | (N,) int | Label, 0 to 9. |
| `batch` | (N,) int | Recording batch, 1 to 3. |
| `fold` | (N,) int | Test fold of the child-independent split (StratifiedGroupKFold, 5 folds, random_state 0). |
| `age` | (N,) float | Age of the child in years. |
| `gender` | (N,) str | `female` or `male`. |

`metadata/samples.csv` repeats `sample_id`, `child`, `batch`, `digit` and `fold` without the pixels, in the same order.

Before use, read `DATA_NOTICE.md`.
