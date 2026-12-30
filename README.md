# Lead Conversion Prediction

Predicting which sales leads will convert, so a sales team can call the most promising ones first, and checking that the model still works on **months it has never seen**.

![Cumulative gains on out-of-time months](reports/figures/gains_curve_oot.png)

## Business problem

A bank's telemarketing team has far more leads than it can call, and only about 1 in 10 converts. Calling at random wastes most of the team's time. The goal is a model that ranks leads by their chance of converting **before** the call is made.

## Data

[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full`): 41,188 telemarketing contacts from a Portuguese bank, May 2008 to Nov 2010, with client profile, contact history and monthly macro-economic indicators. Target: did the client subscribe to a term deposit (`y`).

Source: Moro, S., Cortez, P. & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems. License: CC BY 4.0.

## Approach

| Step | What was done | Why |
| --- | --- | --- |
| Timeline rebuild | This copy of the data is shuffled with no year. Each calendar month was recovered from its unique monthly macro index values and assigned to 2008, 2009 or 2010. | Makes an honest out-of-time test possible |
| Leakage removal | Dropped `duration` (call length), which is only known after the call ends | A model must work before the call |
| Feature engineering | Split `pdays = 999` into a "contacted before" flag, kept `unknown` as a category, capped `campaign` and built age bands using development-period statistics only | No information from test months leaks into training |
| Imbalance handling | `class_weight='balanced'` and XGBoost `scale_pos_weight`, all tuned on F1-macro | Accuracy is misleading when 90% of leads are "no" |
| Models | Logistic Regression, Random Forest and XGBoost with GridSearchCV (5-fold stratified) | Compare a linear baseline with tree ensembles |
| Blend + threshold | Blend weights and decision threshold picked on out-of-fold predictions | Better than the default 0.5 cut-off, without touching test data |
| Out-of-time test | Trained on May 2008 to Jun 2010, tested on Jul to Nov 2010 | Mirrors real use: predict next months' leads |
| Drift recalibration | Re-picked the threshold on Jul 2010 only, final test on Aug to Nov 2010 | Shows how to react when conversion rates shift |

## Results

| Metric | In-period test | Out-of-time, original threshold | Out-of-time, recalibrated |
| --- | --- | --- | --- |
| Leads | 8,002 | 868 | 868 |
| Base conversion rate | 10.1% | 48.5% | 48.5% |
| ROC-AUC | 0.77 | 0.79 | 0.79 |
| F1-macro | 0.69 | 0.52 | **0.70** |
| Precision (converters) | 41% | 54% | 70% |
| Recall (converters) | 48% | 98% | 67% |
| Leads flagged | 12% | 88% | 46% |
| Lift over base rate | **4.0x** | 1.1x | 1.4x |

The two out-of-time columns cover Aug to Nov 2010, after Jul 2010 was used for recalibration.

**Key findings**

- In-period, the model flags 12% of leads with 4x the base conversion rate.
- In the later months, conversion jumps from 10% to about 50%. The model's **ranking still holds** (ROC-AUC 0.77 to 0.79), but the old threshold flags almost everyone. Re-picking the threshold on a single month of new data lifts F1-macro from 0.52 to 0.70 without retraining.
- Calling the top 30% of ranked out-of-time leads reaches 47% of all converters at an 80% hit rate, against 51% when calling at random.
- Macro conditions (euribor rate, employment, consumer confidence) and the outcome of the previous campaign drive the predictions most.

<p float="left">
  <img src="reports/figures/monthly_volume_conversion.png" width="62%" />
  <img src="reports/figures/feature_importance.png" width="36%" />
</p>

## Repository structure

```
lead-conversion-prediction/
├── data/bank_marketing.csv              # UCI Bank Marketing (shuffled copy)
├── notebooks/lead_conversion_prediction.ipynb
├── reports/figures/                     # charts saved by the notebook
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook lead_conversion_prediction.ipynb
```

Runs end to end in about 2 minutes on a laptop.

## Next steps

- Schedule monthly threshold recalibration and drift monitoring
- Calibrate probabilities so scores read as real conversion chances
- Pick the threshold from business costs (cost of a call vs value of a conversion)
