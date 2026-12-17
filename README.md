# Finding the pump: reading wafer maps with AI

Two models read 811,457 real wafer maps (WM-811K). One finds wafers that look abnormal, the other names the defect pattern. Where they disagree, the wafer goes to an engineer.

> *In 1854 John Snow found the cause of a cholera outbreak by mapping deaths and spotting the cluster around one water pump. On a wafer, the pump is a tool or a process step.*

## Results (test lots, never seen in training)

| | |
|---|---|
| Patterned wafers flagged | **98.7 %** |
| …and named with the right pattern | **82 %** |
| Normal wafers: released / to an engineer / wrong name | 90 / 7 / 3 of 100 |
| Autoencoder vs. counting bad dies (AUROC) | **0.957** vs. 0.803 |

All thresholds are set on validation lots and measured once on test lots. The split is by lot, so wafers from one lot never appear in both training and test.

## Approach

| Question | Model | Why |
|---|---|---|
| Is the wafer abnormal, and where? | Convolutional **autoencoder**, trained on normal wafers only | Needs no labels, so it also reacts to patterns nobody has named |
| Which pattern is it? | **Metric learning** (triplet loss, class prototypes) | Names the pattern, and says *new* when no known pattern is close |

**Decision rule:** both agree → result. They disagree → *uncertain*, to an engineer. Nothing close → *new*.

## What did not work, and what I learned

- **Scratch is the hardest pattern.** Thin lines change few dies, so the autoencoder barely sees them (AUROC 0.81). Metric learning catches them.
- **Feeding the autoencoder's error map into the embedder as a third channel did not help** overall (notebook 04). Loc and Edge-Loc improved, Scratch and Random got worse. The two models are combined at the decision level instead.
- **One global "normal" limit does not fit every product.** My 20 % defect-rate filter removed a large share of one product's normal wafers. Each product needs its own reference.
- **A pattern the system has never seen:** with Scratch held out of training, most Scratch wafers are still flagged, either as *new* or under a wrong name (notebook 05).

## Notebooks

| | |
|---|---|
| `01_data_preparation` | Cleaning, filters, resize to 64 × 64, split by lot |
| `02_autoencoder` | Model 1, scores, comparison with counting bad dies |
| `03_metric_learning` | Model 2, prototypes, per-class accuracy |
| `04_ablation_error_channel` | Experiment: autoencoder error as extra input |
| `05_pipeline_evaluation` | Thresholds, decision rule, test results, unseen pattern |
| `06_unlabeled_wafers` | Applying the pipeline to the 507k unlabelled wafers |

Shared code (models, losses, data loading, decision rule) lives in `src/wafer/`.

## Reproduce

```bash
pip install -r requirements.txt
```

1. Download `LSWMD.pkl` (WM-811K, on Kaggle or from the MIR Lab at National Taiwan University) and place it in `data/`.
2. Run the notebooks in order from the `notebooks/` folder. Training runs only if no saved weights exist.

## Next steps

- **Find the pump:** count patterns per tool and week. WM-811K has no tool history.
- Per-product references for the normal state.
- **Good die, bad neighbourhood:** flag passing dies next to a cluster as a reliability risk.


Data: WM-811K, Wu, Jang & Chen, *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets*, IEEE TSM, 2015.
