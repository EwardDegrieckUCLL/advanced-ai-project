# Learning how an anaesthetist doses propofol: imitation, explainability and reinforcement learning

Eward Degrieck (r0660467) · Advanced AI (distance traject) UCLL · January 11th, 2027

<!-- Target length: ~2 pages in total. Comments like this one are notes to self and are not shown on GitHub. -->

## 1. Introduction

<!--
- Clinical problem: propofol dosing during TIVA, guided by BIS and blood pressure
- Research questions: can a model imitate the anaesthetist? which inputs does it rely on? does RL improve on imitation and on a PID controller, and does the explainability change?
- Short overview of the 4 steps
-->

## 2. Data

<!--
- VitalDB (source, licence, size)
- Selection funnel: 6,388 cases → TIVA → quality filters → final cases (table)
- Preprocessing: 1-min resampling, gaps, artefacts, demographics
- Input sets: PAS-compatible vs all available
- Train/val/test split by caseid
-->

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
