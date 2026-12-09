# Scripts

Each notebook that produced a submission, as a plain Python file. Every notebook cell is
there in the same order: code unchanged, markdown as `#` comments, and a `# %%` line at each
cell boundary (so VS Code can also run them cell by cell). The only addition is a short
block at the top that switches Matplotlib to a non-interactive backend outside Jupyter, so
`plt.show()` doesn't stop the run. Every figure is still saved to `mask_model_output/`.

Run from the repository root (or any folder inside it), with the CUDA build of PyTorch from
`requirements.txt`:

```
python scripts/try11_mask_detection_sincnet_attention.py
```

| script | from notebook | writes | needs first |
|---|---|---|---|
| `try01_mask_detection_training.py` | `mask_detection_training.ipynb` @ `4ab70ab` | `submission.csv` (→ submission1) | – |
| `try02_mask_detection_training.py` | `mask_detection_training.ipynb` @ `63a9bce` | `submission.csv` (→ submission2) | – |
| `try03_mask_detection_training.py` | `mask_detection_training.ipynb` @ `a9f2e8a` | `submission.csv` (→ submission3) | – |
| `try04_mask_detection_training.py` | `mask_detection_training.ipynb` | `submission4.csv` | – |
| `try05_mask_detection_transformer.py` | `mask_detection_transformer.ipynb` | `submission5.csv` | try 4 |
| `try06_mask_detection_sincnet_single.py` | `mask_detection_sincnet_single.ipynb` | `submission6.csv` | try 5 |
| `try06b_sincnet_only_submission.py` | (not a notebook) | `submission7.csv` | try 6 |
| `try07b_mask_detection_sincnet_cv_long.py` | `mask_detection_sincnet_cv_long.ipynb` | `submission8.csv`, `submission9.csv` | try 5 |
| `try08_mask_detection_cnn_swa.py` | `mask_detection_cnn_swa.ipynb` | `submission10.csv` | tries 4, 5, 7b |
| `try09_mask_detection_transformer_swa.py` | `mask_detection_transformer_swa.ipynb` | `submission11.csv` | tries 4, 5, 7b, 8 |
| `try10_mask_detection_sincnet_single_swa.py` | `mask_detection_sincnet_single_swa.ipynb` | `submission12.csv` | try 7b |
| `try11_mask_detection_sincnet_attention.py` | `mask_detection_sincnet_attention.ipynb` | `submission13.csv`, `submission14.csv` | tries 5, 7b, 8, 9 |
| `try12_adabn_ensemble_submission.py` | (not a notebook) | `submission16.csv` | tries 7b, 8, 9, 11 |

Tries 1–3 write `submission.csv`; those files were renamed by hand. Their notebooks were
later overwritten by try 4, so their code comes from the git commits listed.

**Running a script overwrites the outputs of the notebook it came from** (fold models,
probabilities, plots and the submission file). To reproduce the final submission
(`submission16.csv`) from scratch, run tries 4, 5, 7b, 8, 9, 11 and 12 in this order: about
40 hours on a GTX 1650 (try 12 itself takes seconds: it only averages saved predictions).
