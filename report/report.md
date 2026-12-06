# Learning how an anaesthetist doses propofol: imitation, explainability and reinforcement learning

Eward Degrieck (r0660467) · Advanced AI (distance learning) UCLL · exam date: January 11th, 2027

<!-- Target length: ~2 pages in total. Comments like this one are notes to self and are not shown on GitHub. -->

## 1. Introduction

<!--
- Clinical problem: propofol dosing during TIVA, guided by BIS and blood pressure
- Research questions: can a model imitate the anaesthetist? which inputs does it rely on? does RL improve on imitation and on a PID controller, and does the explainability change?
- Short overview of the 4 steps
-->

## 2. Data

### Source

VitalDB (Lee et al., 2022) contains 6,388 non-cardiac surgical cases from Seoul National University Hospital (2016–2017), with time-synchronised monitor and infusion pump data and per-case clinical information (CC BY 4.0). Data was retrieved through the VitalDB API on 6 December 2026.

### Case selection

Cases were first selected on track presence and clinical information, then on the downloaded track data during maintenance (incision to end of surgery):

| Step | Cases |
| --- | --- |
| All cases | 6,388 |
| Required tracks (BIS, propofol target, remifentanil target, HR, arterial or cuff MAP) | 3,339 |
| No continuous vasoactive or dexmedetomidine infusion | 3,182 |
| General anaesthesia, elective surgery | 2,870 |
| Propofol and remifentanil infused, propofol ≥ 20 min | 2,772 |
| Volatile agents ≤ 3 min | 2,558 |
| BIS available ≥ 80% of minutes | 2,500 |
| Arterial line, or no cuff gap > 15 min | 2,482 (1,238 arterial line) |

### Data collection

25 numeric tracks were downloaded at 1-second resolution for the 2482 selected patients. Physiologically implausible values were removed, and data was aggregated to 1-minute steps: the mean for continuous signals (e.g. BIS, heart rate, arterial blood pressure and SpO2), the last value for pump settings and cuff measurements. Remifentanil from 20 and 50 µg/mL syringes was combined to one value.

Because the monitor repeats the last cuff value, new cuff measurements were detected from value changes, and their age was added as an input (with a maximum of 15 min). Static inputs are age, sex, height, weight and a baseline MAP/HR before propofol started (available in 77% and 96% of cases, respectively). A countdown starting 15 min before the end of surgery mimics the surgeon's closing announcement. The end of the operation is added to the dataset.

The primary prediction values are the propofol and remifentanil target concentration in the next minute. The secondary prediction are the future BIS values over 5, 10, and 15 minutes.

The final dataset contains [X] patient-minutes.

Model input includes data which is both clinically relevant and is a possible input or output parameter of the Python Anesthesia Simulator (PAS).

Models will be trained in order of complexity:

| Model class | Input |
| --- | --- |
| Multivariate (linear) regression | Data at a given moment |
| Classic machine learning | Data at a given moment |
| Standard neural network | Data at a given moment |
| Long Short-Term Memory | Sequential data from the past until moment of prediction |

Data for classic machine learning are preprocessed by one hot encoding categoric variables and standardizing continuous variables.

### Observations

Anaesthesia start times are charted in the EMR at 5-minute intervals and precede the recording start in 92% of cases; propofol targets change only about [X] times per hour, which makes the persistence baseline strong.

## 3. Model & Methods

<!--
- Step 1: persistence baseline, linear regression, MLP, LSTM
- Step 2: permutation importance (+ SHAP / integrated gradients); expected ranking written down beforehand
- Step 3: closed loop in PAS; PID baseline
- Step 4: behaviour cloning → PPO fine-tuning
-->

## 4. Results & Evaluation

<!--
- Steps 1–2: MAE overall and at change moments, vs baselines
- Steps 3–4: BIS 40–60, MAP < 65, overshoot, time to target, total propofol (PID vs imitation vs RL)
- Explainability before vs after RL
-->

## 5. Challenges & Future Work

<!--
- Problems encountered and how they were solved
- Limitations (see project plan section 9)
- Possible extensions
-->

## 6. Contributions

<!--
- GenAI use: summary of notes/genAI-log.md
- Datasets: VitalDB (Lee et al., 2022)
- Libraries: vitaldb, pandas, numpy, PyTorch, scikit-learn, PAS, Stable-Baselines3, imitation, ...
-->

## References

<!-- Add each paper when it is used; verify each one exists. -->
