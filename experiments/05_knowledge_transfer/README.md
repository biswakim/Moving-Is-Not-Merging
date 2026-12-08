# Does fusion transfer knowledge? (Kaggle)

All runs use Tiny-ImageNet with a 6-layer Parent A and a 12-layer Parent B, five parent pairs, paired
tests and Holm correction. Shared library: `msot_ops.py`, `vit_lib.py`, `fuse_runner.py`, `rotalign.py`,
`msot_plus.py`, `alloc.py`, `split_lib.py`, `vit_train.py`.

| Notebook (`notebooks/`) | Source | Paper | Needs |
|---|---|---|---|
| `msot_plus_calibrated_fusion.ipynb` | `run_plus.py` | appendix: data-aware zero-shot variants | parents from experiment 02 |
| `msot_beat_lines.ipynb` | `run_lines.py` | Sec. 7.1, LiNeS-style schedules, curvature allocation | Tiny-ImageNet parents from experiment 02 |
| `msot_annealed_fusion.ipynb` | `run_anneal.py` | Sec. 7.1, random control and annealing | same |
| `msot_class_split_fusion.ipynb` | `run_split.py` | Sec. 7.2, class-split parents (trains them, about 2 h) | nothing |
| `msot_class_split_shared_init.ipynb` | `run_split.py` (`MSOT_CONDITIONS="cross,same"`) | Sec. 7.2, shared initialisation | the class-split run's output |
| `msot_class_split_lowdata.ipynb` | `run_lowdata.py` | Sec. 7.3, 1/5/10% of the data | the class-split run's output |
| `msot_stitching.ipynb` | `run_stitch.py` | Sec. 7.4, stitching and its ablations | the class-split run's output (low-data output optional) |

Key definitions, all in code:

- **Random control:** `alloc.random_directions` and `alloc.ramp_times_target`. Parent B moves toward a
  freshly initialised network at the same total displacement and depth profile as the fused child.
- **Class-stitched head:** `split_lib.stitch_head`, with the label-free offset from `split_lib.balance_offset`.
- **Stitched child:** `split_lib.StitchedNet`. Stitch maps come from `split_lib.fit_stitch`
  (`bures_paired` is ours; `bures`, `procrustes`, `lstsq` and `identity` are the ablations).

Each driver runs offline on synthetic data with `MSOT_DRYRUN=1`. `tests/test_alloc.py` checks the
equal-displacement allocation.
