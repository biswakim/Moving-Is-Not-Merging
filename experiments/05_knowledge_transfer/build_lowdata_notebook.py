import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "split_lib.py", "vit_train.py")
INTRO = r"""# Class-split fusion with little data: does Parent A's knowledge beat a random restart?

**Why.** With full data, the random-ramp control (Parent B moved toward random weights at the same
displacement, with the same stitched head; shrink-and-perturb with a depth schedule) beat every fused
child, even on Parent A's own classes. With 100k images and 10 epochs, whatever Parent A knows is cheap to
relearn, so loosening Parent B wins. Here relearning is expensive: every child is fine-tuned on only
**1%, 5% or 10% of the training images** (5, 25 or 50 per class). Random weights can't supply A's classes
from 5 images each, so if fusion carries A's knowledge, it should show here.

**What runs.** The same children as the class-split run (independent pairs), rebuilt exactly; each is
fine-tuned 20 epochs per fraction on all 200 classes. The report gives each fraction's curves, accuracy on
each half, and paired tests: the key line is *ours − CONTROL*, also on Parent A's 100 classes alone.

**Inputs.** Click *Add Input* and attach **results.zip** from the class-split run (it holds
`split_parents/`). Nothing is retrained.

**Settings.** Turn **Internet** on (Tiny-ImageNet download) and use **GPU T4 x2**.
*Save & Run All*: about 2 hours (135 short runs). Resumable: attach this notebook's output too and run
again."""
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
build("run_lowdata.py", "msot_class_split_lowdata.ipynb")
