import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
LIBS = ("msot_ops.py", "vit_lib.py", "fuse_runner.py", "rotalign.py", "msot_plus.py", "alloc.py", "split_lib.py", "vit_train.py")
INTRO = r"""# Complementary-knowledge fusion: parents trained on different classes

**Why.** With parents trained on the same data, fine-tuning a child ramped toward **random** weights beat
every fused child (44.4% vs 41.7% on Tiny-ImageNet, 0/5 pairs favouring Parent A). In that setting
Parent A knows nothing Parent B can't relearn. Here it does: **Parent A (6 layers) is trained only on
100 Tiny-ImageNet classes, Parent B (12 layers) only on the other 100.** Every child is tested on all
200 classes, zero-shot and after fine-tuning on all 200 classes. Random weights can't stand in for A's
half, so this is where fusion can beat both parents and the control.

**Ours.** A is rotated into B's residual basis (centred Procrustes on activations of 1,024 unlabelled
images), then B's layers move toward A along the Bures paths with a depth ramp (t = 0.65 budget). The
**class-stitched head** takes A's (rotated) head rows for A's classes and B's rows for B's classes, with
one label-free offset that balances the two halves. No distillation, no labels before fine-tuning.

**Baselines and controls** (all fine-tuned identically):
- both parents fine-tuned;
- Parent B + stitched head (the head alone);
- **control**: B ramped toward random weights at the same displacement, with the same stitched head;
- the previous unaligned ramp, naive averaging, the paper's MSOT pipeline;
- the ensemble of the two parents (zero-shot).

**Inputs.** None needed: the parents are trained here (about 2 hours), then 45 fine-tuning runs
(about 2.5 hours). To resume, attach this notebook's earlier output and run again.

**Settings.** Turn **Internet** on and use **GPU T4 x2**.
- Quick check: `MSOT_QUICK="1"` (about 30 minutes, short training).
- Full run: *Save & Run All*, about 4.5 hours.
- Shared-initialisation pairs too: `MSOT_CONDITIONS="cross,same"` (about 2.5 hours more)."""
def build(driver, out):
    cells = [new_markdown_cell(INTRO),
             new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")        # "1" = quick setup check\nos.environ.setdefault("MSOT_CONDITIONS", "cross")   # "cross,same" adds shared-initialisation pairs\n\n!pip install -q POT==0.9.7'),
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
build("run_split.py", "msot_class_split_fusion.ipynb")
