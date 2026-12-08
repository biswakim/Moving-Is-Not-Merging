import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "vit_train.py")
INTRO = r"""# Beating the LiNeS-style depth ramp after fine-tuning

On Tiny-ImageNet, a LiNeS-style depth ramp (interpolation weight growing linearly with depth) was the
best fused child after 10 epochs of fine-tuning. It ended 0.56 points above the better parent, beating
our curvature allocation, which kept ~60% of layers as pure Parent B.

This notebook tests three changes against that ramp, on the same Bures-path family, at the
**same total displacement**, with the same fine-tuning recipe and data order:
1. **Smooth curvature allocation**: t ~ sqrt(D)/KL-probe, so every layer gets a positive share.
2. **Per-matrix-group times** (QKV, attn-out, FFN-in, FFN-out, LayerNorm) instead of one per layer.
3. **Residual-stream rotation** of Parent A, which the ramp lacks.

It also includes the ramp at a larger budget (so the baseline isn't under-tuned) and the paper
pipeline as a reference.

**Inputs.** Click *Add Input* and attach the zip with `parents/tin_Parent_*_seed*.pth`
(results__1__2.zip). For CIFAR-100 as well, attach the zip with `vit_parents/` and set
`MSOT_SETTINGS="tin,cifar100"`.

**Settings.** Turn **Internet** on and use **GPU T4 x2**.
- Quick check: `MSOT_QUICK="1"` (about 20 minutes).
- Full Tiny-ImageNet run: *Save & Run All*, about 2-2.5 hours (35 fine-tuning runs).

Runs are resumable: attach this notebook's output and run again."""
def build(driver, out):
    cells = [new_markdown_cell(INTRO),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")        # "1" = quick setup check\nos.environ.setdefault("MSOT_SETTINGS", "tin")   # "tin,cifar100" to add CIFAR-100\n\n!pip install -q POT==0.9.7'),
             new_markdown_cell("## 0. Library files")]
    for fn in LIBS:
        cells.append(new_code_cell(f"%%writefile {fn}\n" + open(fn).read()))
    for chunk in re.split(r"^# %%", open(driver).read(), flags=re.M):
        if not chunk.strip():
            continue
        if chunk.startswith(" [markdown]"):
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n", 1)[1].strip().splitlines())
            cells.append(new_markdown_cell(body))
        else:
            cells.append(new_code_cell(chunk.strip("\n")))
    nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
    nbformat.validate(nb); nbformat.write(nb, out); print(out, len(cells), "cells")
build("run_lines.py", "msot_beat_lines.ipynb")
