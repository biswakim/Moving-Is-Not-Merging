"""Assemble the MSOT+ Kaggle notebook from the tested sources."""
import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py")
INTRO = r"""# MSOT+: data-aware fusion with a small calibration set (no training)

Tests five changes to the pipeline on the **existing parents** of the re-run
(CIFAR-100 and Tiny-ImageNet, 6 vs 12 layers, 5 seeds, shared- and independent-initialisation pairs).
No parent is trained, and no child is fine-tuned. Every child is built from weights plus one
calibration set of **1,024 training images**.

1. **Gaussian barycenter of each linear map**, weighted by the input second moments each parent
   feeds it (a Fisher / Gauss-Newton barycenter):
   W* = (Σ w_k G_k)^-1 Σ w_k G_k W_k.
2. **Bures repair**: each LayerNorm output channel is moved, by the 1-D Gaussian OT map, onto the
   Wasserstein barycenter of the parents' channel distributions. This is folded exactly into the
   LayerNorm gain and bias.
3. **Residual-stream rotation**: Parent A is re-expressed in Parent B's residual basis by
   orthogonal Procrustes on calibration activations, or by the best permutation.
4. **Curvature-allocated steps**: per-layer interpolation weights that minimise the predicted KL at
   the same total displacement as a uniform t.
5. **Order-preserving 1-D OT depth plan** (the linear-depth split) instead of FGW.

Each child is compared with the paper pipeline, naive averaging, the better parent and the
parents' ensemble. Statistics are paired over parent pairs, with Holm correction within each family.

**Inputs.** Click *Add Input* and attach:
- the earlier ViT re-run output, containing `vit_parents/Parent_*_seed*.pth`;
- and/or the Tiny-ImageNet run, containing `parents/tin_Parent_*_seed*.pth`.

Either a notebook output or an uploaded results zip works. Settings whose checkpoints are missing
are skipped.

**Settings.** Turn **Internet** on (for the datasets) and use a GPU (T4 is enough). Expect about 1–2
hours for both datasets. Run with `MSOT_QUICK="1"` first (about 10 minutes), then
*Save Version → Save & Run All*. Results are resumable: attach this notebook's own earlier output to
continue."""


def build(driver, out):
    cells = [new_markdown_cell(INTRO),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")   # "1" = quick setup check\n\n'
                           '!pip install -q POT==0.9.7'),
             new_markdown_cell("## 0. Library files")]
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


build("run_plus.py", "msot_plus_calibrated_fusion.ipynb")
