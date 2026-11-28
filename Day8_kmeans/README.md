# Day 8: K-Means Clustering, Unsupervised Learning, Bayes Learning, KNN & LDA

## Overview
This project implements K-Means clustering and Linear Discriminant Analysis (LDA) from scratch in Python, compares them against Scikit-learn implementations, and covers foundational concepts in Unsupervised Learning, Bayes Learning, and K-Nearest Neighbors (KNN).

## Algorithms
- **K-Means Clustering**: Unsupervised centroid-based clustering minimizing within-cluster sum of squared distances (SSE / inertia).
- **Linear Discriminant Analysis (LDA)**: Supervised dimensionality reduction and classification maximizing Fisher's criterion (ratio of between-class scatter to within-class scatter).

## Datasets
All datasets are generated synthetically in-code using `sklearn.datasets.make_blobs` with fixed random seeds for reproducibility:
- **Synthetic K-Means Data**: 300 samples, 3 centers, 2 features
- **Synthetic LDA Data**: 200 samples, 3 centers, 4 features

## Implementation Details

### 1. Theory & Conceptual Understanding (`report/`)
- K-Means fundamentals: objective, K parameter, steps, distance metrics, centroids, elbow method, limitations
- Unsupervised learning: clustering vs classification, SSE interpretation, elbow method, feature scaling, outliers, hard/soft clustering
- K-Means numerical problems: manual iterations, centroid updates, SSE calculation, elbow method interpretation
- Bayes Learning: Bayes' theorem, prior/posterior/likelihood, MAP estimation, Naive Bayes, diagnostic testing
- KNN: lazy learning, distance metrics, K selection, feature scaling, overfitting, curse of dimensionality

### 2. Python Implementation from Scratch (`code/notebooks/`)

**K-Means Clustering (`KMeansFromScratch`):**
1. Centroid initialization (random selection from data points)
2. Distance calculation (Euclidean distance to all centroids)
3. Cluster assignment (nearest centroid)
4. Centroid update (mean of assigned points)
5. Iteration until convergence
6. Inertia calculation (within-cluster SSE)

**Linear Discriminant Analysis (`LDAFromScratch`):**
1. Compute class-wise means and overall mean
2. Construct Within-Class Scatter Matrix ($S_W$)
3. Construct Between-Class Scatter Matrix ($S_B$)
4. Solve generalized eigenvalue problem: $S_W^{-1} S_B$
5. Select top discriminant components (max $C-1$)
6. Project data onto discriminant subspace

### 3. Comparison with Scikit-learn
- **K-Means**: Scratch inertia matches Scikit-learn inertia on the synthetic dataset.
- **LDA**: Both produce `(200, 2)` projections from 4D data.

## Results & Visualizations (`output/`)
- `kmeans_k2.png`, `kmeans_k3.png`, `kmeans_k4.png` — K-Means clustering results for $K=2, 3, 4$
- `elbow_method.png` — Elbow method curve for optimal $K$ selection (elbow at $K=3$)
- `lda_projection.png` — LDA 2D projection of 4D data

## Project Structure
```
Day8_kmeans/
├── code/
│   └── notebooks/
│       ├── 01_kmeans_exploration.ipynb
│       └── 02_lda_exploration.ipynb
├── output/
├── report/
│   ├── A1_K_Means_Clustering_MCQ_answers.txt
│   ├── A2_Unsupervised_Learning_answers.txt
│   ├── A3_K_Means_Problems_answers.txt
│   ├── A4_Bayes_Learning_answers.txt
│   └── A5_KNN_MCQ_answers.txt
└── README.md
```

## How to Run
```bash
cd code/notebooks
jupyter notebook
```

To execute the notebooks non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace 01_kmeans_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_lda_exploration.ipynb
```

## Key Takeaways
1. K-Means is unsupervised; LDA is supervised — fundamental difference in objective and label usage.
2. K-Means minimizes within-cluster SSE; LDA maximizes Fisher's criterion.
3. The Elbow Method helps select $K$ by identifying diminishing returns in SSE reduction.
4. Feature scaling is essential for distance-based algorithms like K-Means and KNN.
5. In Bayesian learning, posterior probability depends on both prior (prevalence) and likelihood (evidence).
