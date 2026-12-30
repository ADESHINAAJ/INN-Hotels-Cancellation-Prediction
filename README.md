# INN Hotels: Predicting Booking Cancellations

Logistic regression and decision trees for flagging hotel bookings likely to be cancelled. The selected tree reaches **F1 0.75 on the test set** with rules short enough for hotel staff to read. A larger tree reaches 0.81.

> **Context:** Project for the Classification module of my Applied Data Science programme. INN Hotels is a simulated hotel group in Portugal. The data has 36,275 bookings from July 2017 to December 2018, of which 32.8% were cancelled.

---

## The problem

A missed cancellation leaves an empty room. A false alarm risks treating a loyal guest badly. Models are therefore chosen on F1, which balances the two.

---

## Results

70/30 split, 10,883 test bookings:

| Model | Test accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic regression, threshold 0.50 | 0.805 | 0.631 | 0.729 | 0.676 |
| Logistic regression, threshold 0.42 | 0.803 | 0.704 | 0.694 | 0.699 |
| Logistic regression, threshold 0.37 | 0.796 | 0.740 | 0.666 | 0.701 |
| Decision tree, unpruned | 0.871 | 0.812 | 0.795 | 0.803 |
| **Decision tree, pre-pruned (selected)** | **0.835** | **0.783** | **0.728** | **0.754** |
| Decision tree, cost-complexity pruned | 0.869 | 0.856 | 0.766 | 0.808 |

**Why not the highest score?** The selected tree has at most six levels and 50 leaves, and scores the same on training and test data (F1 0.754 for both). The cost-complexity tree finds more cancellations but is far too large to explain, and I chose its pruning level using the test set, so its score is slightly optimistic.

---

## Technical choices (and why)

- **Logistic regression first,** to see the direction and size of each effect. I removed variables with p-values above 0.05 and checked for multicollinearity.
- **Threshold tuning.** Lowering the cut-off from 0.50 to 0.42 raised recall from 0.63 to 0.70.
- **Pre-pruning by grid search:** maximum depth 6, at most 50 leaves, balanced class weights.
- **Outliers:** one room price above €500 was capped, and 9 or 10 children was replaced with 3.

---

## What the data shows

- **Lead time is the strongest signal.** The tree's first split is at 151 days before arrival.
- **Special requests signal commitment.** 20% of bookings with a request were cancelled, against 43% without. In the logistic model, each extra request lowers the odds of cancelling by 77%.
- **Online bookings are cancelled more often** than offline or corporate ones.
- **Cancellations peak in summer and fall in winter:** 45% in July and 40% in June, against 13% in December and 2% in January.

**Example rule:** a booking made online, 14 to 151 days ahead, with no special requests and no parking space is usually predicted to be cancelled.

---

## Limitations

- **Random split.** A real system predicts future bookings, so a split by date would be a fairer test.
- **18 months of data** is not enough to separate seasonal effects from one-off ones.
- **No cost figures,** so the threshold is based on F1 and not on money.

**Next steps:** split by date, choose the threshold from the cost of an empty room, and compare with other model families, which I did in [INN-Hotels-Advanced-ML](https://github.com/ADESHINAAJ/INN-Hotels-Advanced-ML).

---

## Repository structure

```
INN-Hotels-Cancellation-Prediction/
├── README.md
├── INN_Hotels.ipynb
├── data/INNHotelsGroup.csv
└── requirements.txt
```
