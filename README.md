# FPSO Equipment Failure Analysis

Predictive maintenance system for an FPSO (Floating Production Storage and Offloading) unit. Detects equipment failures **7 cycles in advance**, converting reactive repair into planned maintenance.

---

## The Dataset Challenge

The dataset has two fundamental constraints that shaped every technical choice:

- **800 cycles total — 10 failure events — 66 failure cycles (8.25% of data)**
- After splitting: approximately **84 positive training samples**

With fewer than 100 labeled failures, standard ML assumptions break down. A model predicting "normal" every cycle scores 91.75% accuracy while catching zero failures. PR-AUC on the minority class is the only meaningful metric.

---

## What Was Found

### Failure Profile

![Failure timeline — 10 distinct events across 800 cycles](img/01_failure_timeline.png)

10 distinct failure events, ranging from 1 cycle (transient spike) to 18 cycles (prolonged overload). Failures are spread across all operating configurations — no single preset combination is exclusively at fault.

### Failure Archetypes (K-Means, K=3)

K-Means clustering on failure-period sensor readings reveals three root-cause archetypes, each requiring a different corrective action:

![Sensor deviation profile per failure cluster](img/03_cluster_profiles.png)

| Cluster | Dominant sensor | Root cause |
|---------|----------------|------------|
| 0 | VibrationX, Y, Z | Mechanical / structural — bearing wear, imbalance, misalignment |
| 1 | Temperature, Pressure | Thermal / hydraulic overload — coolant loss, blockage |
| 2 | Frequency | Electrical / control instability — resonance, speed controller anomaly |

### What Drives the Predictions (SHAP)

![SHAP feature importance — mean absolute SHAP value per feature](img/05_shap_importance.png)

Rolling mean and rolling std of **VibrationZ, VibrationX, and Frequency** over the preceding 5 and 20 cycles are the top contributors. **Gradual trend drift, not point-in-time spikes**, is the strongest pre-failure signal. Preset configuration has minimal impact — failures occur across all operating regimes.

---

## The Model

**LightGBM** inside a `SelectKBest → LightGBM` pipeline, selected for highest PR-AUC and best recall on the test set.

### Features (36 → 30 selected)

| Group | Count | What it captures |
|-------|-------|-----------------|
| Rolling avg (5c, 20c) | 12 | Trend level per sensor |
| Rolling std (5c, 20c) | 12 | Instability per sensor |
| Diff | 6 | Cycle-over-cycle rate of change |
| Preset flags | 3 | Operating regime and regime transitions |
| K-Means distances | 3 | Proximity to each of the 3 failure archetypes |

The 3 K-Means distance features are fitted **exclusively on training failure cycles** — no test information crosses the split boundary.

### Model Performance

![PR curve, ROC curve, and confusion matrix for all evaluated models](img/04_model_comparison.png)

PR-AUC is the primary metric. With 8.25% positive rate, ROC-AUC is misleading — a model can exceed 0.85 ROC-AUC while still missing most failures.

### Uncertainty on the Test Estimate

![Train vs Test PR curves with 95% bootstrap CI shaded band](img/04_pr_ci_band.png)

With only ~35 positive cycles in the test set, a single PR-AUC number carries high variance. The shaded band shows the **95% bootstrap confidence interval** (2 000 resamples) on the test PR curve — the interval width is the honest representation of how stable the estimate is on this dataset size.

---

## Alarm System

The deployed pipeline issues a **failure alarm 7 cycles before the event**.

```
New cycle data
      │
      ▼
engineer_features()     rolling avg, rolling std, diff, preset flags
      │
      ▼
K-Means distances       proximity to 3 failure archetypes (train-fitted)
      │
      ▼
SelectKBest → LightGBM  predict_proba → failure probability score
      │
      ▼
Fβ threshold (β=1.5)    score ≥ threshold → ALARM
                        missing a failure costs more than a false alert
```

**Threshold tuning:** the decision threshold is optimised for Fβ with β=1.5, which weights recall higher than precision. In a maintenance context, a missed failure (unplanned downtime, safety risk) is more costly than an unnecessary inspection.

---

## Production Monitoring

![Hellinger distance drift report — raw sensor distributions train vs production](img/06_drift_report.png)

Three layers run continuously once the model is deployed:

| Layer | Metric | Alert trigger |
|-------|--------|---------------|
| **Sensor drift** | Hellinger distance on raw sensors | Warn ≥ 0.15 · Alert ≥ 0.25 |
| **Model performance** | PR-AUC on newly labelled cycles | Drop > 15 pp from baseline |
| **Alarm quality** | False-negative rate | FNR > 20% over any 30-cycle window |

**Drift is monitored on raw sensors only** — not on engineered features. Rolling stats and K-Means distances always look different near failures; that is the signal the model runs on, not deployment drift. Watching them for distribution shift produces systematic false alerts.

**Retraining triggers:**
1. Hellinger ≥ 0.25 on two or more raw sensors in the same window.
2. PR-AUC drops below 0.40.
3. Any confirmed missed failure.

**Retraining strategy:** walk-forward — append new labelled cycles, keep test on the most recent failure events, re-optimise the Fβ threshold, save new pipeline artefact with version tag.

---

## Requirements

```
pandas numpy matplotlib seaborn scikit-learn lightgbm xgboost shap scipy openpyxl joblib
```
