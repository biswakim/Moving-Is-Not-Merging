# MSOT follow-up experiments (Kaggle)

Two notebooks address the three open points from the paper review.

| Notebook | Question | Needs | Runtime (2x T4) |
|---|---|---|---|
| `msot_followup1_depthplan_finetune.ipynb` | (2) why the FGW plan beats proportional assignment; (3) is there a fine-tuning payoff over simply training Parent B more? | the output of the earlier ViT run (its `vit_parents/` checkpoints) | about 5.5 h |
| `msot_followup2_generality.ipynb` | (1) does "Bures's advantage is step length" hold on Tiny-ImageNet and 13x parents? | nothing (trains Tiny-ImageNet parents); 13x only from attached original checkpoints | about 4-5 h |

## Running
1. Import each notebook (*File → Import Notebook*), then set **Internet → On** and **Accelerator → GPU T4 x2**.
2. Notebook 1: *Add Input* → *Your Work* → the earlier ViT notebook. Attach the version whose
   output contains `vit_parents/Parent_A_seed0.pth` and the other checkpoints.
3. Notebook 2 (optional): to fuse the paper's own parents, upload them as a Kaggle Dataset
   and attach it. Files named as the original code saved them, such as
   `tin_Parent_A_seed0_best.pth` or `L_Parent_B-12_seed2_best.pth`, are picked up
   automatically. The 13x setting runs only if its checkpoints are attached; training 13x
   parents here would take about 18 GPU-hours each.
4. Run once with `MSOT_QUICK="1"` in the first cell (about 15 minutes) to check the setup,
   then set it to `"0"` and use *Save Version → Save & Run All*.
5. Both notebooks resume. If a session ends, attach that version's output and run again.

The two notebooks use about 10 of Kaggle's 30 weekly GPU hours. They can run at the same
time if your account allows two GPU sessions.

## What each experiment measures
**Experiment 2 (depth plans).** Six plans, each with Bures at t = 0.4, 0.5 and 0.6, so they
can be compared both at t = 1/2 and at equal displacement:
- FGW (entropic), FGW exact, FGW hard (top block, no synthesis);
- FGW with the Parent-A blocks relabelled at random (same split pattern, wrong pairing);
- proportional (no synthesis), and proportional with linear blending of neighbours (synthesis everywhere).

In offline checks on your real checkpoints, the splitting plans also move the child less
(displacement about 0.30 against 0.32–0.34), so step length is one candidate explanation the
equal-displacement comparison tests.

**Experiment 3 (fine-tuning payoff).** Five children per independent pair are fine-tuned for
15 epochs at lr 3e-4, with the same data order within a pair:
- naive averaging;
- the full pipeline;
- Bures at t = 1/4;
- matched-step Euclidean at t = 1/4;
- **Parent B itself**.

Reported: accuracy per epoch, epochs to recover the better parent, and paired tests against
"Parent B with the same compute" and against naive averaging. The logit ensemble of the
parents is reported as an upper reference.

**Experiment 1 (generality).** The re-run's full 22-child design (shared- and
independent-initialisation pairs), with the same statistical families. It adds the
single-global-weight check and the Bures/Euclidean displacement ratio.

## Outputs (`/kaggle/working`)
- Notebook 1: `followup_depthplans.jsonl`, `finetune/*.done` (per-epoch accuracies),
  `followup_anchor_report.txt`, `followup_anchor_finetune.png`
- Notebook 2: `followup_tin.jsonl`, `followup_large.jsonl` (if 13x attached),
  `followup_generality_report.txt`, `followup_generality_figure.png`, `parents/`

## Files
`msot_ops.py` (fusion operators), `vit_lib.py` (ViT, data, training, fine-tuning, plan variants),
`fuse_runner.py` (job queue, child specs, statistics), `vit_train.py` (one training or
fine-tuning run), `run_anchor.py` / `run_generality.py` (the notebook cells),
`build_notebooks.py`. Offline check: `MSOT_DRYRUN=1`.
