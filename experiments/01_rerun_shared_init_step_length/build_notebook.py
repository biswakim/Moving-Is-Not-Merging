"""Assemble the Kaggle notebook from the tested sources."""
import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

INTRO = r"""# MSOT on CIFAR-100 ViTs: does fusion depend on shared initialisation?

The BERT run showed that independently pretrained Transformers do not fuse zero-shot with any of
the paper's operators. It also showed that Bures's advantage over Euclidean at a fixed step comes
from moving the weights less.

The paper's ViT parents were trained under a protocol that sets the seed right before each model
is built. A Parent A and Parent B with the same seed therefore start from identical embeddings
and identical first six blocks (checked in cell 2). This notebook tests whether that is why the
paper's ViTs fuse.

**Design.**
- Train 5 seeds of the paper's 6-layer and 12-layer CIFAR-100 ViTs, using the paper's recipe and
  architecture (`vitparents.py`, verbatim).
- Fuse each Parent A with the Parent B of the **same seed** (the paper's protocol) and with the
  Parent B of the **next seed** (independent). The same trained parents appear in both
  conditions; only the shared initialisation differs.

| block | what it tests |
|---|---|
| factorial 3×3 | {Bures, Euclidean, identity pad} × {Sinkhorn, Hungarian, none}, FGW depth plan |
| step size | t = 0.10, 0.25, 0.5 for Bures, Euclidean, and Euclidean **matched** to Bures' displacement: is Bures a better direction, or a smaller step? |
| baselines | naive averaging, parents, the reduced data-free pipeline |
| diagnostics | residual-stream correlation between A and B, residual-aligned fusion |

**Statistics.** Within each condition the parent pair is the unit (n = 5): paired t or Wilcoxon,
chosen by Shapiro–Wilk, with Holm correction within each family. Between conditions, pairs are
matched by Parent A's seed.

**Kaggle settings.** Turn **Internet** on. Set the accelerator to **GPU T4 x2**: parents train
two at a time, one per GPU. The full run is 10 parent trainings, each 12-layer about 30–60 min
and each 6-layer about 10–20 min, so roughly 3–5 h of wall time, then a few minutes of fusion.
Check the per-epoch time in the progress lines. Do a first run with `MSOT_QUICK="1"`
(2 seeds, 2–3 epochs, about 10 min) to check the setup. For the real run, use *Save Version →
Save & Run All*.

**Resuming.** Checkpoints and results are written to `/kaggle/working`. If a session ends, attach
that version's output as input data and run again; finished parents and fusions are skipped. If
you have the paper's own parent checkpoints, named `Parent_A_seed{s}.pth` / `Parent_B-12_seed{s}.pth`
with a matching `.done` file, they are reused the same way.

**Outputs.**
- `msot_vit_results.jsonl`
- `msot_vit_results_report.txt` (tables and tests)
- `msot_vit_results_tests.csv`
- `msot_vit_results_figure.png` (retention vs displacement, both conditions)
- `vit_parents/` (checkpoints and training logs)

*The fusion operators (`msot_ops.py`) are the same code as the BERT run. They match the paper's
original `phase3meso`/`phase4micro` on ViT blocks to 1.7e-6. Phase I is reconstructed from the
paper's text. The paper does not specify augmentation; this notebook uses random crop (4-px pad)
plus horizontal flip.*"""

cells = [new_markdown_cell(INTRO),
         new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")   # "1" = 2 seeds, 2-3 epochs: '
                       'checks the setup in ~10 min\n\n!pip install -q POT==0.9.7'),
         new_markdown_cell("## 0. Library files (written to disk so the training subprocesses can import them)")]
for fn in ("msot_ops.py", "vit_lib.py", "vit_train.py"):
    cells.append(new_code_cell(f"%%writefile {fn}\n" + open(fn).read()))
for chunk in re.split(r"^# %%", open("run_vit.py").read(), flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#")
                         for l in chunk.split("\n", 1)[1].strip().splitlines())
        cells.append(new_markdown_cell(body))
    else:
        cells.append(new_code_cell(chunk.strip("\n")))
cells.append(new_code_cell('from IPython.display import Image, display\n'
                           'png = os.path.splitext(CFG["results_path"])[0] + "_figure.png"\n'
                           'if os.path.exists(png):\n    display(Image(png))'))
nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbformat.validate(nb)
nbformat.write(nb, "msot_vit_shared_init_kaggle.ipynb")
print(len(cells), "cells")
