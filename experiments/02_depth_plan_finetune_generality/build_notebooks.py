"""Assemble the two follow-up Kaggle notebooks from the tested sources."""
import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "vit_train.py")

INTRO_ANCHOR = r"""# MSOT follow-up 1: what does the FGW plan buy, and is there a fine-tuning payoff?

This notebook answers two open questions from the re-run, using its **10 trained parents**.
No new parents are trained.

**Experiment 2: the depth plan.** In the re-run, the FGW plan beat proportional slot
assignment by about 5 points. Three things differ between them: how many slots are
synthesised from two Parent-A blocks, which blocks are paired, and how far the child moves
from Parent B. Six plans separate these, each run with Bures at t = 0.4, 0.5 and 0.6, so they
can also be compared at equal displacement.

**Experiment 3: the fine-tuning payoff.** Five children of each independent pair are fine-tuned
for the paper's 15 epochs, with identical data order within a pair:
- naive averaging;
- the full pipeline;
- Bures at t = 1/4;
- matched-step Euclidean at t = 1/4;
- **Parent B itself**, the control for "would the same compute on Parent B do as well?".

**Inputs.** Click *Add Input* and attach the output of the earlier ViT run, the version whose
output contains `vit_parents/Parent_*_seed*.pth`. Turn **Internet** on and use **GPU T4 x2**.

**Runtime.** Experiment 2 takes about 30–40 minutes. Experiment 3 is 25 fine-tuning runs of
the 12-layer model, about 25 minutes each, two at a time on two GPUs, so about 5 hours.
Use `MSOT_QUICK="1"` first (about 15 minutes), then *Save Version → Save & Run All*. To resume
after a session ends, attach this notebook's own previous output as well."""

INTRO_GEN = r"""# MSOT follow-up 2: does the step-length result hold beyond the CIFAR-100 anchor?

The re-run showed that Bures's advantage over Euclidean interpolation disappears once a
Euclidean blend moves the weights exactly as far. That was shown only at the CIFAR-100
anchor and on BERT. This notebook runs the same 22-child design (shared- and
independent-initialisation pairs) on:

- **Tiny-ImageNet**: 6-layer vs 12-layer ViTs, 64×64 inputs, 8×8 patches, 200 classes,
  evaluated on the labelled validation split, as in the paper. Parents are trained here: 5 seeds.
- **13× larger parents**: d_model = 384, 12 heads, FFN 1536 (10.8M / 21.4M parameters).
  These are fused **only from attached checkpoints**, because training them here would take
  about 18 GPU-hours per 12-layer parent.

**Using the paper's own parents.** Attach any checkpoints named like the original code's
output, `tin_Parent_A_seed0_best.pth`, `L_Parent_B-12_seed3_best.pth` and so on. They are
picked up automatically and replace training for that setting. With the original 13×
checkpoints attached, the 13× setting is included.

**Settings.** Turn **Internet** on and use **GPU T4 x2**. Training 10 Tiny-ImageNet parents
takes roughly 3–4 hours of wall time; fusion and evaluation take about 30 minutes per setting.
Use `MSOT_QUICK="1"` first, then *Save Version → Save & Run All*."""


def build(driver, intro, out):
    cells = [new_markdown_cell(intro),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")   # "1" = quick setup check\n\n'
                           '!pip install -q POT==0.9.7'),
             new_markdown_cell("## 0. Library files (written to disk so the GPU subprocesses can import them)")]
    for fn in LIBS:
        cells.append(new_code_cell(f"%%writefile {fn}\n" + open(fn).read()))
    for chunk in re.split(r"^# %%", open(driver).read(), flags=re.M):
        if not chunk.strip():
            continue
        if chunk.startswith(" [markdown]"):
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#")
                             for l in chunk.split("\n", 1)[1].strip().splitlines())
            cells.append(new_markdown_cell(body))
        else:
            cells.append(new_code_cell(chunk.strip("\n")))
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
    nbformat.validate(nb)
    nbformat.write(nb, out)
    print(out, len(cells), "cells")


build("run_anchor.py", INTRO_ANCHOR, "msot_followup1_depthplan_finetune.ipynb")
build("run_generality.py", INTRO_GEN, "msot_followup2_generality.ipynb")
