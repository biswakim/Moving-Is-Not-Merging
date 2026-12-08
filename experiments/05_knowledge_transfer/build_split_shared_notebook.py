import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "split_lib.py", "vit_train.py")
INTRO = r"""# Class-split fusion, shared initialisation

**Why.** With parents trained on disjoint halves of Tiny-ImageNet and independently initialised, every
fused child beat both fine-tuned parents (ours +3.3 points), but the **random-ramp control** beat every
fused child (38.5% vs 37.4%, 0/5 pairs), even on Parent A's own classes. Merging usually works only when
the models share a starting point, so this run tests the one regime left: **shared initialisation**.
Parent A and Parent B with the same seed start from identical embeddings and identical first six blocks
(the paper's protocol). The parents already trained in the last run are exactly these, so nothing is
retrained.

**What runs.** The same nine children as before, plus one for this regime: the Bures depth ramp with the
stitched head and **no rotation**, since the parents start in the same basis. The report shows the
independent and shared conditions side by side; the key line is *ours − CONTROL*.

**Inputs.** Click *Add Input* and attach **results.zip** (the last run's output: the ten trained
parents, `split_parents/`, and the finished independent-pair runs). The notebook reads them straight
from the zip, nested zips included.

**Settings.** Turn **Internet** on (for the Tiny-ImageNet download) and use **GPU T4 x2**.
*Save & Run All*: about 2.5 hours (50 fine-tuning runs). Resumable: if the session stops, attach this
notebook's output as well and run again."""
def build(driver, out):
    cells = [new_markdown_cell(INTRO),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")        # "1" = quick setup check\nos.environ.setdefault("MSOT_CONDITIONS", "cross,same")   # cross runs come from the attached results.zip\n\n!pip install -q POT==0.9.7'),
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
build("run_split.py", "msot_class_split_shared_init.ipynb")
