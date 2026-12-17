# Finding the pump: reading wafer maps with AI

![From John Snow's cholera map to wafer maps](figures/finding_the_pump.png)

In 1854 John Snow mapped the cholera deaths in Soho and saw that they clustered around one water pump. The cluster led him to the cause. Wafer maps work the same way: a cluster of failing dies points to a tool or a process step. That step is the pump.

I studied geoinformatics (reading maps) and now study AI engineering (finding patterns). This project combines the two on 811,457 real wafer maps from the public WM-811K dataset.

## What it does

Two models answer the questions an engineer asks about a wafer:

| Question | Model | Why this model |
|---|---|---|
| Is this wafer abnormal, and where? | Convolutional autoencoder, trained only on normal wafers | Needs no defect labels, so it also reacts to patterns nobody has named yet |
| Which pattern is it? | Metric learning (triplet loss, one prototype per class), like face recognition | Gives the pattern a name, and says "new" when no known pattern is close |

If both models agree, the wafer gets a result. If they disagree, it goes to an engineer. The model sorts, the engineer decides.

## Results

Measured once on test lots the models never saw. All thresholds were fixed on validation lots before that.

| | |
|---|---|
| Patterned wafers flagged | 98.7 % |
| ...and given the right pattern name | 82 % |
| 100 normal wafers | 90 released, 7 to an engineer, 3 with a wrong pattern name |
| Autoencoder vs. simply counting bad dies (AUROC) | 0.957 vs. 0.803 |

Per pattern, Edge-Ring, Center, Near-full and Random are named correctly in about 90 % of cases. Loc and Scratch are the hardest (64 % and 61 %); most of the rest goes to an engineer rather than getting a wrong name.

## What did not work, and what I learned

- **Scratches are hard for the autoencoder.** A thin line changes few dies, so the reconstruction error stays small (AUROC 0.81). Metric learning catches 90 % of them at the same false-alarm rate.
- **Blurring the error map helps, but not at the edge.** Blurring lets single random bad dies fade and keeps clusters. Edge-Ring got worse, because its error sits in the outermost ring. It now has its own edge score.
- **Giving the embedder the autoencoder's error map as a third input did not help** (notebook 04). Loc and Edge-Loc improved, Scratch and Random got worse. I combine the two models at the decision step instead.
- **One limit for "normal" does not fit every product.** I removed `none` wafers with more than 20 % bad dies. For one product that removed about a third of its normal wafers, because that product is normally close to 20 %. Each product needs its own reference.
- **A pattern the system has never seen.** I trained a second embedder without any Scratch wafers. On all Scratch wafers, 74 % were still flagged: 19 % went to an engineer as new or uncertain, 55 % under a wrong name. 26 % were missed.

## How this would be used in a fab

- **Find the pump:** count each pattern per tool and per week. A rising count points to a process step. WM-811K has no tool history, so this step is not in the project.
- **Protect the customer:** passing dies right next to a cluster are a reliability risk. Automotive screening handles them as "good die, bad neighbourhood".
- **One reference per product** for what normal looks like.

## Notebooks

| Notebook | Content |
|---|---|
| `01_data_preparation` | Cleaning, filters, resize to 64 x 64, split by lot |
| `02_autoencoder` | Model 1, error maps, comparison with counting bad dies |
| `03_metric_learning` | Model 2, prototypes, accuracy per pattern |
| `04_ablation_error_channel` | Experiment: autoencoder error as extra input |
| `05_pipeline_evaluation` | Thresholds, decision rule, test results, unseen pattern |
| `06_unlabeled_wafers` | The pipeline on the 507k wafers that never had a label |

Models, losses, data loading and the decision rule live in `src/wafer/`, so every notebook uses the same code.

## Run it yourself

Python 3.11, PyTorch with CUDA. I trained on an RTX 4070 laptop GPU.

```bash
pip install -r requirements.txt
mkdir data
```

1. Download `LSWMD.pkl` (WM-811K, on Kaggle or from the MIR Lab at National Taiwan University) into `data/`.
2. Run the notebooks in order from the `notebooks/` folder. Models are trained only if no saved weights are found in `data/`.

The split is made by lot (80 / 10 / 10, seed 42), so no lot appears in both training and test. A fresh run can give slightly different numbers than the ones above.

## Data

WM-811K: M.-J. Wu, J.-S. R. Jang and J.-L. Chen, *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets*, IEEE Transactions on Semiconductor Manufacturing, 2015.

Cholera map: own plot of John Snow's data (1855), digitised by W. Tobler (HistData).
