# Teacher–student pairs (Kaggle)

Five 12-layer teachers are trained on CIFAR-100 and a 6-layer student is distilled from each.
Each teacher–student pair is fused zero-shot with Bures and Euclidean synthesis, with and without
alignment, at several interpolation times and at matched displacement (paper Sec. 6.5 and appendix).

Run `msot_teacher_student_kaggle.ipynb` on Kaggle (**Internet → On**, **GPU T4 x2**); use
`MSOT_QUICK="1"` in the first cell for a short check. `run_pairs.py` is the notebook's source and
`build_notebook.py` regenerates the notebook. Results: `results/03_teacher_student/`.
