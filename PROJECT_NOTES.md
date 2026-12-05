# Student Placement Prediction Using Machine Learning
## Abstract
This project demonstrates binary classification of simulated student placement outcomes using academic and skills attributes. A local web interface provides predictions, rule-based improvement suggestions and model evaluation. The dataset is synthetic and results cannot establish real-world employability.
## Problem, objectives and proposed system
Manual assessment may be inconsistent. This prototype illustrates a reproducible workflow for data preparation, model comparison, prediction and reporting. It is an educational tool, not an automated screening system.
## System design
Data flow: Student → Web form → Validation → ML pipeline → Prediction → Result and SQLite history.
Training: Synthetic CSV → Stratified split → Five-fold grid search → Select highest CV AUC → Test evaluation → Persist pipeline.
Use cases: Student enters scores, views result, downloads report, views analytics and manages history.
ER: History(id PK, created, inputs JSON, probability, prediction). No names or identifying information collected.
## Algorithms
Logistic regression models log-odds; decision trees split features; random forests aggregate trees; KNN uses neighbors; SVM separates classes; Gaussian Naive Bayes uses conditional Gaussian likelihoods. Imputation and scaling are fitted inside training folds. ROC-AUC measures ranking, accuracy counts correct predictions, precision measures correctness of positive predictions, recall measures coverage of positives, F1 balances precision and recall.
## Testing and results
See models/metrics.json for actual measured metrics. Backend integration test exercises home, JS, metrics, prediction, history, CSV export, deletion and invalid input. JavaScript syntax checked. Browser visual and end-to-end interaction testing not performed.
## Limitations and future work
Synthetic labels depend on assumed relationships. Real placement outcomes depend on labor market, institution and opportunities. Obtain representative consented data, evaluate calibration and subgroup performance, validate future cohorts and improve security before any deployment. Never use this demonstration for hiring decisions.
## References
- Scikit-learn documentation: https://scikit-learn.org/stable/
- Python documentation: https://docs.python.org/3/
- Pandas documentation: https://pandas.pydata.org/docs/
## Viva preparation
1. What is the target? Binary placed/not placed.
2. Why supervised learning? Training records contain labels.
3. Why classification? The output is categorical.
4. Why split data? To assess generalization on unseen samples.
5. Why stratify? Preserve class proportions.
6. Why cross-validation? Estimate performance across folds.
7. Why scale? Distance and regularization can depend on feature scale.
8. Why impute? Handle missing feature values.
9. What is leakage? Information unavailable at prediction time enters training.
10. Why a pipeline? Fit preprocessing and model consistently without leakage.
11. What is overfitting? Learning training noise instead of general patterns.
12. What is ROC-AUC? Ranking discrimination across thresholds.
13. What is precision? TP/(TP+FP).
14. What is recall? TP/(TP+FN).
15. What is F1? Harmonic mean of precision and recall.
16. What is accuracy? Fraction classified correctly.
17. What is a confusion matrix? Counts of actual versus predicted classes.
18. What is logistic regression? A probabilistic linear classifier.
19. What is a decision tree? Recursive feature-based splits.
20. What is random forest? Ensemble of randomized trees.
21. What is KNN? Classification from nearby examples.
22. What is SVM? Margin-based classifier.
23. What is Naive Bayes? Probabilistic classifier with conditional independence assumption.
24. What is hyperparameter tuning? Searching model settings using validation.
25. Why Joblib? Persist and reload trained pipeline.
26. Why SQLite? Lightweight local persistent history.
27. What is permutation importance? Performance decrease after shuffling a feature.
28. Are recommendations ML outputs? No, they use explicit rules.
29. Is the dataset real? No, synthetic with a reproducible seed.
30. Does probability guarantee placement? No; it is a simulated estimate.
## Presentation outline (12 slides)
Title; problem; objectives; dataset; architecture; preprocessing; algorithms; evaluation; website; results; limitations and future scope; conclusion and references.
