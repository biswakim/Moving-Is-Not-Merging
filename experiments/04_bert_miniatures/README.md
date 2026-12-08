# MSOT on pretrained BERT — Kaggle experiment

This experiment tests the paper's claims on **pretrained** heterogeneous-depth Transformers.
The parents are 12 disjoint pairs drawn from the BERT miniatures (Turc et al., 2019), at widths
128–768 and up to 110M parameters. Nothing is trained. Children are scored zero-shot by
masked-token accuracy on WikiText-103 (test split).

## Run on Kaggle
1. Create a new notebook, then *File → Import Notebook* and select `msot_pretrained_bert_kaggle.ipynb`.
2. Under Settings, set **Internet → On** and **Accelerator → GPU T4 x2**.
3. First run a check: in the first cell, set `MSOT_QUICK` to `"1"` and choose *Run All*. It runs
   one pair (H=128, 4 vs 6 layers) in a few minutes. Check that:
   - the parents' accuracies are well above 0.10 (otherwise the checkpoints have no MLM head);
   - the tier-0 line shows errors around 1e-15.
4. Set `MSOT_QUICK` back to `"0"` and choose *Save Version → Save & Run All*. This takes about
   1–2 h and downloads about 3 GB. Outputs appear under the version's **Output** tab.
5. If a session dies, attach that version's output as input data and run again. The JSONL is
   picked up automatically and finished pairs are skipped.

## Outputs (`/kaggle/working`)
- `msot_bert_results.jsonl` — raw rows, one per child
- `msot_bert_results_report.txt` — tables and tests
- `msot_bert_results_tests.csv` — every comparison, with CI, d_z, p and Holm-corrected p
- `msot_bert_results_table.tex` — appendix table
- `msot_bert_results_factorial.png` — figure

## Files
- `msot_bert.py`: the fusion operators. Phases II–IV are ports of the paper's code; Phase I is reconstructed.
- `run_experiment.py`: the driver and analysis. It is the source of the notebook cells.
- `build_notebook.py`: regenerates the notebook from the two files above.
- `test_analysis.py`: a known-answer test for the statistics (planted effects are recovered).
- Offline pipeline check: `MSOT_DRYRUN=1 python run_experiment.py` runs with random-init models and no downloads.

## Diagnostics (added after the first QUICK run collapsed)
- `resal_*`: Parent A's residual-stream coordinates are permuted onto Parent B's before fusion.
  The permutation is matched on activation correlations; it preserves A's function, which is
  checked at runtime. This tests Prop. 2's one-sided case.
- `tsweep_*`: the micro step uses t = 0.10 or 0.25 instead of 0.5.
- `abl_*_matonly`: B's LayerNorms and biases are kept, and only the matrices are fused.

## Reading the results honestly
- **Matched-displacement control.** If Euclidean blending with Bures' step size does as well as
  Bures, the advantage comes from moving less, not from matching distributions. Report it
  either way.
- **Data contamination.** WikiText comes from Wikipedia, which is in BERT's pretraining data.
  This raises every model's absolute accuracy equally and does not bias the paired contrasts.
- **Child retains Parent B's embeddings and MLM head**, exactly as in the paper's pipeline;
  `agree_B` and `rel_disp_from_B` show how far each child moved from Parent B.
