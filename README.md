# Millcheck

**A steel inspector has time to double-check 78 of 388 fault labels. Which ones should go first?**

[Open the inspection queue](https://mekala27-45.github.io/millcheck/) · [Explore errors](https://mekala27-45.github.io/millcheck/#errors) · [Try a measurement](https://mekala27-45.github.io/millcheck/#model) · [Model card](MODEL.md) · [Batch API](API.md)

[![Millcheck verification](https://github.com/mekala27-45/millcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/mekala27-45/millcheck/actions/workflows/ci.yml)

![Of 92 classification errors, ranking by lowest confidence puts 37 in the first 78 cases and leaves 55 outside the queue.](review.svg)

The network classified 296 of 388 held-out faults correctly. That leaves 92 mistakes.
Millcheck ranks the cases without seeing their labels, then reveals how many mistakes
an inspector would have had a chance to correct.

## Try the decision

1. Keep the budget at 78 and change the ranking rule. A uniform random sample would include **18.5 errors on average**. The smallest gap between the two leading classes brings **40** into view. The queue still leaves 52 mistakes unseen.
2. Open **Error map** and choose the cell where the network mistook bumps for other faults. Follow any rank to inspect the scores and measurements.
3. In **Inspect the batch**, switch between **Only network correct** and **Only linear correct**. The network fixed 43 errors from the linear model and introduced 27. Both models missed 65 cases.

| Review first | Errors in 78 slots | Errors outside | Share of all 92 errors in queue |
| --- | ---: | ---: | ---: |
| Lowest confidence | 37 | 55 | 40.2% |
| Smallest top-two probability gap | 40 | 52 | 43.5% |
| Highest entropy | 37 | 55 | 40.2% |
| Uniform random, expected | 18.5 | 73.5 | 20.1% |

**Did the smallest gap consistently beat lowest confidence?** At the same 78 slots
on 20 additional splits, the gap rule queued more errors on eight, tied on three
and queued fewer on nine. Open **Compare the same budget across 20 more splits**
in the demo to check [all 389 budget settings](MODEL.md#split-sensitivity).

These are retrospective results on one split. A queued mistake still needs a correct
human review. Every example has a known fault. There are no healthy plates, so this
model cannot detect the absence of a fault or decide whether a plate can ship.

## How it works

- **Training.** [NumPy code](train.py) fits a linear classifier and a two-hidden-layer neural network from scratch. Both use 27 standardized measurements and seven outputs. Training, temperature calibration and testing use separate rows.
- **Calibration.** Temperature scaling lowered neural log loss from 0.6515 to 0.6160 without changing the winning labels. The linear model still had the smaller calibration error. The [model card](MODEL.md) includes class-specific failures and limits on generalization.
- **Browser.** [JavaScript inference](docs/core.mjs) runs locally, checks every neural probability against the Python export, and ranks cases without using ground truth. Export the full order, review flags, model predictions and labels as CSV. Measurements entered in Model lab stay in the browser.
- **Service.** The [Python API](serve.py) uses the same weights, accepts batches of up to 512 cases and marks the least confident cases for review. It uses only the standard library. A [non-root Docker image](Dockerfile) packages the weights and service.

## Run locally

With Python 3.11 or later, serve the demo and open [localhost:8081](http://127.0.0.1:8081/).

```sh
python -m http.server 8081 --bind 127.0.0.1 --directory docs
```

To use the local JSON service instead, run `python serve.py`. [API examples](API.md) cover single predictions, batches and Docker.

## Verify and retrain

Use Python 3.12 and Node 22 to match CI. The data and trained weights are included.

```sh
python -m pip install "numpy>=2.2,<3" "playwright>=1.50,<2"
python -m playwright install chromium
python -m unittest discover -v
node --test
node make_figure.mjs --check
python check_browser.py
python sensitivity.py --check
```

To regenerate both models and this figure, run `python train.py` followed by
`node make_figure.mjs`. Rerun the checks to compare the fresh export. CI also
starts the Docker image and checks readiness, probabilities and the review decision.

## Data and attribution

M. Buscema, S. Terzi and W. Tastle (2010), [Steel Plates Faults](https://doi.org/10.24432/C5J88N),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [bundled file](data/Faults.NNA) preserves the original row order from this
[archived copy](https://github.com/yogeshhk/TeachingDataScience/blob/537fa97eb06459256018a62766de091a037cc974/Code/mlcoep/datasets/session08_featureselection/Faults.NNA).
Training checks its SHA-256 digest after normalizing line endings. The replay
selects test rows, converts one-hot labels to class indices and adds predictions.
