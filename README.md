Contextual Consistency and Stability of Shapley-Based Explanations for Network Intrusion Detection

This repository contains the source code, derived experimental results, and figures supporting the study:

Evaluating Contextual Consistency and Stability of Shapley-Based Explanations for Network Intrusion Detection

Author: Jakub Wisniewski  
School of Computing, University of North Florida

Overview

This project investigates the reliability of local SHAP explanations for
machine-learning-based network intrusion detection.

The study evaluates two complementary properties of explanations:

1. Contextual consistency - whether the direction of a SHAP attribution
   agrees with whether the corresponding feature value is relatively closer
   to benign or attack traffic in the training data.

2. Explanation stability - whether model predictions and SHAP explanations
   remain similar when small stratified portions of the training data are
   removed and the model is retrained.

A Random Forest classifier is evaluated using the NF-UNSW-NB15-v2 network
intrusion detection dataset.

Repository Structure

├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
│
├── data/
│   └── README.md
│
├── src/
│   ├── config.py
│   ├── train_deduplicated_baseline.py
│   ├── run_explanation_analysis.py
│   ├── run_stability_analysis.py
│   ├── run_phase3_synthesis.py
│   └── run_phase4_robustness.py
│
├── outputs/
│   ├── baseline/
│   ├── phase1_explanation_analysis/
│   ├── phase2_stability_analysis/
│   ├── phase3_synthesis/
│   │   └── figures/
│   └── phase4_robustness/
│
└── paper/
    └── figures/
