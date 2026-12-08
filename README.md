# Moving Is Not Merging: Step Length, Random Controls and Stitching in Heterogeneous-Depth Transformer Fusion

Code and results for the ICML 2027 submission of the same title (anonymised for review).

We decompose a three-scale optimal-transport (OT) pipeline for fusing Transformers of different depths:
fused Gromov–Wasserstein (FGW) layer correspondence, Hungarian/Sinkhorn neuron and head alignment, and
Bures–Wasserstein block synthesis. We then ask whether fusion transfers knowledge. In brief:

- **Zero-shot**, Bures synthesis beats Euclidean interpolation by 16.6 points on CIFAR-100, while hard
  alignment and the graph-topology term have no detectable effect. The gain is a **step-length** effect:
  a Euclidean blend that moves as far as the Bures map does as well.
- **After fine-tuning**, moving the deeper parent the same distance toward **random weights** beats every
  fused child in all six regimes tested, including parents trained on disjoint class halves and
  fine-tuning on 1% of the data.
- The shallower parent's knowledge is real when data are scarce, but weight averaging destroys it.
  **Stitching** the parents' intact layers with one closed-form, pairing-aware Gaussian OT map keeps it.

## Layout

```text
pipeline/                       the original MSOT pipeline and its CIFAR-100 / Tiny-ImageNet sweeps
  src/fusion/                   phase0 (width), phase1 (graph), phase2 (FGW), phase3 (Bures/Euclidean), phase4 (Hungarian/Sinkhorn)
  src/experiments/              tier0 anchor, tier1 depth sweep, tier2 factorial/mechanisms, width, large parents, Tiny-ImageNet
  src/baselines/                naive averaging, identity padding, CLAFusion-style DP, logit ensemble
  results/raw/runs.jsonl        registry of every pipeline run (612 records)
  scripts/verify_headline.py    recomputes the headline 16.57-point result from the registry
  make_figures.py               figures from the registry
experiments/
  01_rerun_shared_init_step_length/   CIFAR-100 re-run: shared vs independent initialisation, matched-step control
  02_depth_plan_finetune_generality/  FGW vs proportional depth plans, fine-tuning control, Tiny-ImageNet re-run
  03_teacher_student/                 distilled students fused with their teachers
  04_bert_miniatures/                 independently pretrained BERT miniatures
  05_knowledge_transfer/              random control, class split, low data, stitching, data-aware variants
results/                        result files of every experiment above (reports, per-run JSON, tests)
  paper_tables/                 the per-pair tables behind Figure 1 and Section 7
figures/make_fig_control_and_stitching.py   draws Figure 1 from results/paper_tables/
```

## Where each result comes from

| Paper | Code | Results |
|---|---|---|
| Pipeline (Sec. 3, Alg. 1) | `pipeline/src/fusion/` | – |
| Factorial decomposition, headline 16.6 points (Sec. 6.1) | `pipeline/src/experiments/tier2_mechanisms.py`, `tier2_ablations.py` | `pipeline/results/raw/runs.jsonl`; check with `pipeline/scripts/verify_headline.py` |
| Depth gap, fine-tuning crossover, macro scale, width, 13× scale, Tiny-ImageNet (Sec. 6.2, App. on further pipeline results) | `pipeline/src/experiments/tier1depthsweep.py`, `width_depth_sweep.py`, `width_mechanisms.py`, `large_parents.py`, `tinyimagenet_headline.py` | `pipeline/results/raw/runs.jsonl` |
| Bures advantage is step length; re-run with independent seeds (Sec. 6.3, App. re-run) | `experiments/01_rerun_shared_init_step_length/` | `results/01_rerun_shared_init_step_length/` |
| Macro-scale gain is also step length: depth plans at equal displacement; fine-tuning control; Tiny-ImageNet re-run (Sec. 6.4, App.) | `experiments/02_depth_plan_finetune_generality/` | `results/02_depth_plan_finetune_generality/` |
| Pretrained Transformers: teacher–student, BERT miniatures (Sec. 6.5, App.) | `experiments/03_teacher_student/`, `experiments/04_bert_miniatures/` | `results/03_teacher_student/`, `results/04_bert_miniatures/` |
| Random control, annealing, LiNeS-style schedules (Sec. 7.1, App.) | `experiments/05_knowledge_transfer/run_lines.py`, `run_anneal.py` | `results/05_knowledge_transfer/lines_schedules/`, `random_control_annealing/` |
| Class-split parents, independent and shared initialisation (Sec. 7.2) | `run_split.py` | `results/05_knowledge_transfer/class_split/` |
| Low-data fine-tuning (Sec. 7.3) | `run_lowdata.py` | `results/05_knowledge_transfer/low_data/` |
| Stitching (Sec. 7.4, Table 2) | `run_stitch.py`, `split_lib.py` | `results/05_knowledge_transfer/stitching/` |
| Data-aware zero-shot variants (App.) | `run_plus.py`, `msot_plus.py` | `results/05_knowledge_transfer/data_aware_zero_shot/` |
| Figure 1 | `figures/make_fig_control_and_stitching.py` | `results/paper_tables/` |

## Running

```bash
pip install -r requirements.txt
```

**Pipeline (CIFAR-100).** From `pipeline/`:

```bash
python testgraph.py                 # smoke test: builds both parents and their block graphs
python scripts/verify_headline.py   # recomputes the headline statistic from the registry
python make_figures.py              # figures from the registry
```

The sweep drivers in `pipeline/src/experiments/` train parents and write to `results/raw/runs.jsonl`.
`setup_env.sh` pins the PyTorch/CUDA build used for the reported runs.

**Experiments 01–05.** Each was run as a Kaggle notebook on two T4 GPUs. Every notebook is self-contained: it
writes its own source files, downloads the data (CIFAR-100 and Tiny-ImageNet via Hugging Face `datasets`;
BERT miniatures via `transformers`), trains or loads the parents, and resumes from its earlier output.

1. Import the notebook (*File → Import Notebook*), set **Internet → On** and **Accelerator → GPU T4 x2**.
2. Run once with `MSOT_QUICK="1"` in the first cell to check the setup, then *Save & Run All*.
3. Notebooks that reuse parents say so in their first cell, and which earlier output to attach.

The `run_*.py` files are the notebooks' sources; `build_*notebook*.py` regenerates each notebook from them.
Each driver also runs offline on synthetic data with `MSOT_DRYRUN=1`, which checks the plumbing on CPU.

Parent checkpoints are not included (about 0.6–1.6M parameters each; every notebook retrains them).

## Statistics

Comparisons are paired at the level of the parent pair (or parent seed), with a paired t-test or Wilcoxon
signed-rank test chosen by a Shapiro–Wilk check, and Holm correction within each family. Where several arms
share a parent seed, values are averaged within the seed before pairing.

## Licence

MIT (see `LICENSE`).
