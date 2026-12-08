import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "vit_train.py")
INTRO = r"""# Transport-annealed fusion: best zero-shot start, best fine-tuned end

**Why.** On Tiny-ImageNet, zero-shot quality and post-fine-tuning quality pull in opposite directions
(Spearman ρ = −0.69 across 14 fused children):
- Children kept close to Parent B score best zero-shot, but stay stuck near Parent B after fine-tuning.
- A depth ramp that pushes the later layers toward Parent A is useless zero-shot, but after 10 epochs
  it beats the better parent by +1.58 (5/5 pairs).

**Method (ours).** Start at the zero-shot-best child: curvature allocation along the Bures paths. Then,
during the first 2 epochs of fine-tuning, slide the transport times along the **same** paths to the
ramp allocation, in equal steps, while all weights train. The zero-shot child and the fine-tuned child
come from one procedure.

**Controls.**
- The same ramp toward a **freshly initialised** network (depth-ramped shrink-and-perturb), at equal
  displacement.
- The same annealing toward random weights.

If these match the Parent-A versions, the gain comes from re-opening Parent B's later layers, not from
fusion.

**Inputs.** Click *Add Input* and attach the zip with `parents/tin_Parent_*_seed*.pth` (results__1__2.zip).
For CIFAR-100 too, attach the zip with `vit_parents/` and set `MSOT_SETTINGS="tin,cifar100"`.

**Settings.** Turn **Internet** on and use **GPU T4 x2**.
- Quick check: `MSOT_QUICK="1"` (about 20 minutes).
- Full Tiny-ImageNet run: *Save & Run All*, about 2 hours (30 fine-tuning runs).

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
build("run_anneal.py", "msot_annealed_fusion.ipynb")
