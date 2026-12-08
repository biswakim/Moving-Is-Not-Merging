import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "split_lib.py", "vit_train.py")
INTRO = r"""# Stitching instead of averaging: reusing class-split parents with an OT stitch

**Why.** In every earlier run, weight averaging (Bures ramp, MSOT, naive) destroyed Parent A's knowledge:
with 1% of the data, Parent A keeps 40% on its classes while every fused child gets about 8%, and the
parents' ensemble (32.6%, no training) beat every fused child. Stitching keeps each parent's layers intact.

**The stitched child.** Parent B's embedding and first *k* blocks form a shared trunk. One branch is the
rest of Parent B; the other is a **linear stitch** into Parent A's blocks from *j* on, then A's head.
A's logits score A's classes, B's logits B's classes, with one label-free offset. No distillation.

**Ours.** The entry point *j* comes from the paper's **FGW depth plan**. The stitch is the **Gaussian OT
(Bures) map fitted with the pairing**: it pushes B's feature distribution exactly onto A's, rotating by
the paired tokens. It's closed form, from 1,024 unlabelled images.

**Ablations.**
- Cut depth k = 3, 6, 9.
- FGW versus proportional entry point.
- Stitch: plain (unpaired) Bures map, Procrustes, least squares (the usual stitching baseline), identity.
- Routed versus summed-probability heads.
- **Control:** the same architecture with A's branch replaced by random weights.
- Training: zero-shot, stitch-only training on 1% and 10% of the images, and full fine-tuning on 1%, 10%
  and 100%.

Earlier runs' numbers on the same pairs, images and seeds are used as baselines: the random-ramp control,
the best fusion child, both parents and MSOT.

**Inputs.** Click *Add Input* and attach
- **results.zip** from the class-split run (required: parents and full-data baselines);
- the **low-data run's results zip** (results__3_.zip; optional, for the low-data baselines).

Nothing is retrained.

**Settings.** Turn **Internet** on and use **GPU T4 x2**. *Save & Run All*: about 4.5 hours (115 runs).
Resumable: attach this notebook's output too and run again."""
def build(driver, out):
    cells = [new_markdown_cell(INTRO),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")        # "1" = quick setup check\n\n!pip install -q POT==0.9.7'),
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
build("run_stitch.py", "msot_stitching.ipynb")
