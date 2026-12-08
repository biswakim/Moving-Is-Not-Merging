# MSOT on CIFAR-100 ViTs: the shared-initialisation test (Kaggle)

The question: do the paper's ViT parents fuse zero-shot only because Parent A and Parent B
started from the same initialisation? The independently pretrained BERTs did not fuse at all.

Under the paper's seeding protocol, the seed is set right before each model is built. As a
result, a same-seed Parent A shares **100%** of its non-head parameters with Parent B at
initialisation, against 0.7% for different seeds. The notebook checks this before training.

## Run on Kaggle
1. *File → Import Notebook* → `msot_vit_shared_init_kaggle.ipynb`.
2. Settings: **Internet → On**, **Accelerator → GPU T4 x2** (one parent per GPU in parallel).
3. Smoke test: set `MSOT_QUICK` to `"1"` in the first cell, then *Run All*. This takes about
   10 minutes; the numbers are meaningless, it only checks the setup.
4. Full run: set `MSOT_QUICK` back to `"0"`, then *Save Version → Save & Run All*. It trains
   10 parents (5 seeds × 6L/12L) with the paper's recipe, roughly 3–5 h, then fuses
   20 pairs × 22 children.
5. If the session ends, attach the version's output as input data and run again. Finished
   parents and fusions are skipped.

If you still have the paper's own parent checkpoints, you can attach them instead of
retraining. Name them `Parent_A_seed{s}.pth` and `Parent_B-12_seed{s}.pth`, each with a
`.done` file beside it; JSON contents such as `{"test_acc": 48.3}` are enough.

## Design
- **Same-seed pairs** (A_s, B_s) follow the paper's protocol. **Cross-seed pairs**
  (A_s, B_{s+1}) are independent. Both use the same trained parents.
- Each pair gets:
  - the factorial (Bures, Euclidean, identity pad × Sinkhorn, Hungarian, none) under the
    FGW depth plan;
  - matched-step Euclidean at t = 0.5, 0.25 and 0.10;
  - the t-sweep;
  - naive averaging;
  - the reduced pipeline;
  - residual-aligned fusion.
- Statistics: the pair is the unit within each condition (n = 5); between conditions, pairs are
  matched by Parent A's seed. Tests are paired t or Wilcoxon (chosen by Shapiro–Wilk), with
  Holm correction within each family.

## Files
- `msot_ops.py`: the fusion operators. They are identical to the BERT run's and match the
  paper's `phase3meso`/`phase4micro` to 1.7e-6.
- `vit_lib.py`: the paper's ViT (verbatim), the training recipe, data, and the ViT fusion
  adapters.
- `vit_train.py`: trains one parent (run as a subprocess).
- `run_vit.py`: the driver and analysis, which form the notebook cells.
- `build_notebook.py`: rebuilds the notebook from the files above.
- Offline check: `MSOT_DRYRUN=1 python run_vit.py` runs on synthetic images on the CPU.

## Assumptions to state if you report this
- The paper specifies only "identical augmentation". This notebook uses random crop (4-px zero
  padding) plus horizontal flip.
- Phase I (graph construction) is reconstructed from the paper's text.
- If the parents' accuracy differs noticeably from the paper's (about 48%), say so; the
  comparison between conditions is unaffected because both conditions use the same parents.
