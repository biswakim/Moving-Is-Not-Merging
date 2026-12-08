import re, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
INTRO = r"""# MSOT on pretrained teacher/student Transformers (66–178M parameters)

This notebook tests the paper's claims on pretrained models whose depth differs by exactly the
paper's anchor gap, 6 versus 12 layers. Each pair is a 12-layer teacher and its distilled
6-layer student. The students were initialised from the teacher's layers (one of every two)
and then distilled (Sanh et al., 2019), so each pair shares a lineage. The independently
pretrained BERT miniatures did not.

| pair | Parent B (12L teacher) | Parent A (6L student) | task |
|---|---|---|---|
| bert-uncased | bert-base-uncased (110M) | distilbert-base-uncased (66M) | masked LM |
| bert-cased | bert-base-cased | distilbert-base-cased | masked LM |
| mbert | bert-base-multilingual-cased (178M) | distilbert-base-multilingual-cased | masked LM |
| roberta | roberta-base (125M) | distilroberta-base (82M) | masked LM |
| gpt2 | gpt2 (124M) | distilgpt2 (82M) | causal LM |

**Per pair (25 children):**
- the factorial {Bures, Euclidean, identity pad} × {Sinkhorn, Hungarian, none};
- matched-step Euclidean at t = 0.10, 0.25 and 0.5, plus the step-size sweep;
- naive averaging;
- the proportional depth plan, with and without blending of neighbouring blocks.

Children are scored zero-shot on WikiText-103 (test): masked-token accuracy with fixed masks
for the encoders, next-token accuracy for GPT-2. Tests treat the pair as the unit (n = 5), with
Holm correction within each family.

**Kaggle settings.** Turn **Internet** on and use **GPU T4 x2** (one GPU is enough). The run takes
about 1.5–2.5 hours. Do a first check with `MSOT_QUICK="1"` (one pair, small evaluation set),
then *Save Version → Save & Run All*. No Hugging Face login is needed.

**Outputs.**
- `msot_pairs_results.jsonl`
- `msot_pairs_results_report.txt`
- `msot_pairs_tests.csv`
- `msot_pairs_results_figure.png`"""
cells = [new_markdown_cell(INTRO),
         new_code_cell('import os\nos.environ.setdefault("MSOT_QUICK", "0")   # "1" = one pair, quick setup check\n\n'
                       '!pip install -q POT==0.9.7'),
         new_markdown_cell("## 0. Library files")]
for fn in ("msot_ops.py", "msot_pairs.py"):
    cells.append(new_code_cell(f"%%writefile {fn}\n" + open(fn).read()))
for chunk in re.split(r"^# %%", open("run_pairs.py").read(), flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n", 1)[1].strip().splitlines())
        cells.append(new_markdown_cell(body))
    else:
        cells.append(new_code_cell(chunk.strip("\n")))
cells.append(new_code_cell('from IPython.display import Image, display\npng = os.path.splitext(CFG["results_path"])[0] + "_figure.png"\n'
                           'if os.path.exists(png):\n    display(Image(png))'))
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                         "language_info": {"name": "python"},
                                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbformat.validate(nb)
nbformat.write(nb, "msot_teacher_student_kaggle.ipynb")
print(len(cells), "cells")
