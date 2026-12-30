# AI-Powered Misinformation Propagation Intelligence Platform

An AI-driven research project that analyzes how misinformation spreads across social networks using Natural Language Processing (NLP), Social Network Analysis (SNA), Graph Neural Networks (GNNs), and Explainable AI (XAI).

## Project Overview

This project focuses on understanding the propagation patterns of misinformation rather than simply classifying news as fake or real.

It analyzes propagation networks to identify influential users, detect communities, study temporal spreading patterns, and predict the future propagation level of misinformation events.

## Objectives

- Analyze misinformation propagation patterns.
- Construct event-based directed propagation graphs.
- Identify influential users using centrality measures.
- Detect communities within propagation networks.
- Analyze propagation growth over different time windows.
- Predict propagation levels using Graph Neural Networks.
- Interpret model predictions using SHAP Explainable AI.

## Dataset

**Twitter15 Rumour Detection Dataset**

- 370 false misinformation events selected for the propagation analysis.
- Six events with negative propagation timestamps excluded from modelling.
- 364 events used for propagation-level modelling.
- Training, validation and testing performed using graph-based representations.

## Methodology

1. **Data Preprocessing:** Extracted propagation-tree information and processed event-level data.
2. **Graph Construction:** Represented each misinformation event as a directed propagation graph.
3. **Temporal Analysis:** Examined propagation growth across multiple observation windows.
4. **Network Analysis:** Calculated degree, betweenness and closeness centrality.
5. **Community Detection:** Applied Louvain community detection to identify propagation communities.
6. **Graph Neural Network Modelling:** Developed and evaluated GCN, GAT and GraphSAGE architectures.
7. **Explainable AI:** Applied SHAP to understand feature contributions to model predictions.

## Final Model

**Weighted GraphSAGE-V5 with Mean Degree Centrality**

- Observation window: 60 minutes
- Node feature: Normalized propagation time
- Graph-level features: Node count, sentiment scores and mean degree centrality.
- Prediction classes: Low, Medium and High propagation.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 75.34% |
| Macro Precision | 78.61% |
| Macro Recall | 75.06% |
| Macro F1-score | 74.71% |

## Explainable AI

SHAP was used to examine:

- Global feature importance.
- Class-wise feature importance.
- Directional feature contributions.
- Individual event predictions.

## Interactive Dashboard

An interactive Streamlit dashboard was developed with the following modules:

- Overview
- Temporal Analysis
- Network Analysis
- Model Evaluation
- Explainable AI
- Rumour Prediction (development in progress)

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NetworkX
- Streamlit
- Pandas and NumPy
- Plotly
- SHAP
- Scikit-learn
- Matplotlib and Seaborn

## Project Structure

```text
Rumour_Propagation_Dashboard/
│
├── app.py
├── data_loader.py
├── prediction_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── dashboard_exports/
    ├── Model evaluation files
    ├── Network analysis files
    ├── Temporal analysis files
    ├── SHAP explanation files
    └── Trained GraphSAGE checkpoint
```

## Current Status

The research analysis, model evaluation and interactive visualization modules have been implemented. Automated prediction for newly uploaded propagation data and external validation using Twitter16 are planned next.

## Research Focus

AI | Cybersecurity | Misinformation Propagation | Graph Neural Networks | Social Network Analysis | Explainable AI