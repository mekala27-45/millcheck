# Millcheck model card

Millcheck ranks **already detected** steel surface faults for a second look.
It assigns a fault type to 27 numeric measurements. It has no images, healthy
plates or product acceptance labels. A confident classification cannot tell a
mill whether to ship a plate.

## What changed on the same 388 examples?

| Model | Correct | Accuracy | Macro F1 | Log loss | Calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear softmax, calibrated | 280 | 72.16% | 0.7490 | 0.7877 | 4.94% |
| Neural network, raw | 296 | 76.29% | 0.7875 | 0.6515 | 8.69% |
| Neural network, calibrated | 296 | 76.29% | 0.7875 | 0.6160 | 6.51% |

The neural network got 43 cases right that the linear model missed. The
reverse happened 27 times. Both missed 65. The linear model still had the
smaller calibration error. Temperature scaling changed confidence without
changing the winning classes.

Of the 90 bumps, the neural network labeled 32 as other faults. Just six
test cases were dirtiness, and three of those were correct. Rare classes
need more examples before anyone can draw firm conclusions.

## Protocol

1. The source has 1,941 distinct measurement vectors. Sort the unique vectors,
   shuffle with NumPy seed 198 and keep identical vectors together. Allocate
   1,165 examples to fitting, 388 to calibration and 388 to the final test.
   The file is sorted by fault type. A row number identifies the original
   record for audit only. The models receive neither row numbers nor labels
   as features.
2. Standardize each input with the fitting sample's mean and population
   standard deviation. Use the same transformation for both models. Hidden
   layers have 48 and 24 ReLU units. The final layer produces seven logits.
   The neural network has 2,695 trainable parameters. The linear model uses
   the same seven outputs without hidden layers.
3. Train for 60 epochs with Adam, shuffled batches of up to 64 and a weight
   penalty of 0.0005. Learning rates are 0.002 for the neural network and
   0.01 for the linear model. Each model starts with its own generator
   initialized with the same seed.
4. On the calibration split only, minimize mean negative log likelihood over
   a positive scalar temperature between 0.05 and 20. Divide all logits by
   the fitted temperature before softmax. The published neural model uses
   1.49535. The linear model uses 1.00937.
5. Score the held-out cases. Macro F1 averages the seven class F1 scores
   equally. Log loss uses natural logs. Expected calibration error averages
   the absolute gap between accuracy and mean top-class confidence in ten
   equal-width bins, weighted by each bin's sample count.

## Split sensitivity

The original comparison at 78 slots favored the top-two gap by three
errors. I checked whether that ordering survived a change in the data split.
For seeds 199 through 218, I reshuffled the distinct vectors and refit the
standardization, models and temperatures. I held the optimizer seed at
198. Within each split the three rules saw the same test cases, scores and
review budget. Ties kept the shuffled input order.

| Rule at 78 slots | Mean errors queued | More than lowest confidence | Same | Fewer |
| --- | ---: | ---: | ---: | ---: |
| Lowest confidence | 41.55 | | | |
| Smallest top-two gap | 41.65 | 8 | 3 | 9 |
| Highest entropy | 39.95 | 4 | 1 | 15 |

The gap rule ranged from four fewer to five more errors than confidence
on individual splits. Its mean advantage was just 0.10 errors. The test
sets overlap, so these 20 comparisons describe sensitivity to the split.
They do not provide 20 independent trials or a confidence interval.

Run `python sensitivity.py --check` to reproduce the checked-in counts
without touching the original weights. Each array in
[the report](docs/sensitivity.json) holds cumulative mistakes for review
budgets 0 through 388. The demo subtracts the confidence count from the
alternative count within each split before tallying wins and losses.

## Limits of the replay

This is one retrospective split. The dataset lacks verified production batch,
mill and collection time identifiers. Nearby measurements could be related,
and a random split cannot establish performance on a new production line.
Counting mistakes in a review queue measures how many errors were available
to catch. It says nothing about whether a reviewer actually corrected them.

## Reproduction

Run `python train.py` from the project root with NumPy installed. It verifies
the input digest, retrains both models and writes `docs/model.json` and
`docs/cases.json`. The second file contains just the test examples with
one-based source row numbers and zero-based class indices. Each record
includes both calibrated probability vectors. The neural model uses `p`
and the linear baseline uses `linear`, each with seven values in the
original target column order. Run `python -m unittest -v test_train` to check the
split, gradients, calibration and every exported prediction. The reference
run used Python 3.14.8 and NumPy 2.5.3. Floating-point libraries may produce
small differences when retraining.

## Data credit

M. Buscema, S. Terzi and W. Tastle (2010), [Steel Plates Faults](https://doi.org/10.24432/C5J88N),
UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The bundled measurements retain their original order. The replay selects
held-out rows, converts one-hot targets to class indices and adds model
probabilities.
