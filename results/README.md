# results/

Generated outputs, committed so the README and slides can reference them.

| path | written by |
|---|---|
| `cnn_no_specaugment/{val,test}_metrics.json`, `{val,test}_pr_curve.png` | `python src/main.py train --no-specaugment` (the final CNN) |
| `cnn/…` | `python src/main.py train` (all augmentations on) |
| `demo_predictions.csv` | `python demo/demo.py` |

The SVM baseline prints its metrics instead of writing files here; see `svm/README.md`.
