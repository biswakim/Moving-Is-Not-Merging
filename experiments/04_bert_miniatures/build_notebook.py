"""Assemble the Kaggle notebook from the tested sources (msot_bert.py + run_experiment.py)."""
import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

INTRO = r"""# MSOT fusion on pretrained Transformers (Kaggle)

Does the paper's decomposition hold for **pretrained** Transformers, at up to 110M parameters,
with no training at all? This notebook runs the paper's fusion operators on the 24 BERT
miniatures of Turc et al. (2019) (`google/bert_uncased_L-{L}_H-{H}_A-{H/64}`, Apache-2.0). They
were pretrained independently, share one vocabulary, and come in six depths at each of four
widths, so they give **heterogeneous-depth** parent pairs. Nothing is trained; each fused child
is scored zero-shot by masked-token accuracy on WikiText-103 (test split), using fixed masks.

**Design.** There are 12 disjoint parent pairs: widths {128, 256, 512, 768}, each crossed with
depths (4 vs 6), (8 vs 12) and (2 vs 10). For each pair we run:

| tier | what it tests | paper claim |
|---|---|---|
| 0 | Props 1–2 on real weights: row permutation, one- and two-sided feature rotation, Sinkhorn mixing, and Hungarian-vs-none through the full block operator | invariance |
| factorial | {Bures, Euclidean, identity pad} × {Sinkhorn, Hungarian, none}, with FGW depth plan | interpolation dominates; alignment null |
| control | Euclidean blend with the step **matched** to Bures' displacement | distributional matching vs "moves less" |
| baselines | naive averaging, Parent A, Parent B | zero-shot collapse; does not beat inputs |
| macro | FGW vs proportional vs α=0 vs α=1 (Bures, no alignment); full vs reduced pipeline | no detectable macro effect |
| diagnostics | residual-stream alignment of A onto B before fusion; smaller micro steps (t=0.1, 0.25); keep B's LayerNorms and biases | why independently pretrained parents collapse |

Statistics treat the **parent pair as the unit**: paired t-test or Wilcoxon, chosen by a
Shapiro–Wilk test on the differences, with Holm correction within each family. This matches the
paper's protocol.

**Kaggle settings.** Turn on **Internet**. Set the accelerator to **GPU T4 x2**; P100 also
works, falling back to CPU if the installed PyTorch has dropped its architecture. The full run
takes about 1–2 h, mostly the Bures maps at width 768 on CPU, and downloads about 3 GB. For a
first check, set `MSOT_QUICK="1"` (one small pair, a few minutes). For the real run, use
*Save Version → Save & Run All* so it continues with the browser closed.

**Outputs** (`/kaggle/working`):
- `msot_bert_results.jsonl` — one row per child, resumable
- `*_report.txt` — all tables and tests
- `*_tests.csv` — every comparison
- `*_table.tex` — appendix table
- `*_factorial.png` — figure

To resume in a new session, attach the previous version's output as input data. The JSONL is
picked up automatically and finished pairs are skipped.

*Phase I (graph construction) is reconstructed from the paper's text: CKA-based node cost and
adjacency. Phases II–IV are ports of the paper's code.*"""

lib = open("msot_bert.py").read()
drv = open("run_experiment.py").read()

cells = [new_markdown_cell(INTRO),
         new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")   # "1" = one small pair, '
                       'a few minutes, to check the setup\n\n!pip install -q POT==0.9.7'),
         new_markdown_cell("## 0. Fusion operators (written to `msot_bert.py` and imported)"),
         new_code_cell("%%writefile msot_bert.py\n" + lib)]
for chunk in re.split(r"^# %%", drv, flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#")
                         for l in chunk.split("\n", 1)[1].strip().splitlines())
        cells.append(new_markdown_cell(body))
    else:
        cells.append(new_code_cell(chunk.strip("\n")))
cells.append(new_code_cell(
    'from IPython.display import Image, display\n'
    'png = os.path.splitext(CFG["results_path"])[0] + "_factorial.png"\n'
    'if os.path.exists(png):\n    display(Image(png))'))

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbformat.validate(nb)
nbformat.write(nb, "msot_pretrained_bert_kaggle.ipynb")
print(len(cells), "cells written")
