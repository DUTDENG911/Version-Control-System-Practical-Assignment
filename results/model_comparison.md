# Model Comparison Across Tiers: Late Delivery Risk

This file compares the late-delivery results saved in the `results/` folder by the group's three model tiers. All three tiers predict the same target, `Late_delivery_risk`, so their models can be ranked together. All numbers are test-set scores from the CSV files listed below. Precision for the low-complexity tier is not stored in its CSV; it is calculated from the stored recall and F1 (precision = F1·R / (2R − F1)) and is marked with *.

## 1. What each tier did

| Tier | Notebook | Results file | Models |
|---|---|---|---|
| Low complexity | `models/low_complexity.ipynb` | `low_complexity_results.csv`, `low_complexity_with_leakage.csv` | KNN, Naive Bayes, Decision Tree |
| High level (ensemble) | `High_Level_Models/ensemble-classifiers-late-delivery.ipynb` | `xgboost_late_delivery_results.csv` | XGBoost, with 3 feature sets |
| Advanced level (deep learning) | `Advanced_Level_Models/deep_learning_delivery_risk_v2.ipynb` | `deep_learning_delivery_results.csv` | Dense NN (MLP), LSTM, 1D-CNN (baseline and tuned) |

| Tier | Train/test split | Features |
|---|---|---|
| Low complexity | Stratified 80/20, seed 42 | 27 numeric columns: all numeric columns except the target and `Days for shipping (real)`, **including ID columns** |
| High level | Stratified 80/20, seed 42 | 25 columns (no IDs or personal data) → 164 after encoding; 82 after feature selection |
| Advanced level | MLP: stratified 80/20, seed 42. LSTM/CNN: chronological or grouped 80/20 windows | 17 columns (no IDs or personal data, plus 3 date features) → 100 after one-hot encoding |

In the test set, 54.8% of orders are late. The Decision Tree, Naive Bayes, KNN, all three XGBoost models and both Dense NN models use the same stratified 80/20 split with seed 42 on the same target and dataset, so **they are scored on exactly the same 36,104 test orders** and can be compared directly. The sequence models (LSTM, 1D-CNN) are tested on different rows (later time windows), so their comparison with the others is only approximate.

## 2. All late-delivery models, ranked by F1

| Rank | Model | Tier | Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | **Decision Tree** | Low | Stratified | **0.829** | 0.845* | **0.841** | **0.843** | n/a |
| 2 | Tuned Dense NN (MLP) | Advanced | Stratified | 0.720 | 0.850 | 0.594 | 0.699 | 0.779 |
| 3 | Dense NN (MLP) | Advanced | Stratified | 0.720 | **0.856** | 0.588 | 0.697 | 0.776 |
| 4 | XGBoost + SelectFromModel (82 features) | High | Stratified | 0.715 | 0.849 | 0.584 | 0.692 | **0.808** |
| 5 | LSTM (seq_len=5) | Advanced | Chronological | 0.713 | 0.835 | 0.590 | 0.692 | 0.763 |
| 6 | XGBoost, all features (164) | High | Stratified | 0.713 | 0.851 | 0.579 | 0.689 | 0.803 |
| 7 | 1D-CNN (seq_len=5) | Advanced | Chronological | 0.702 | 0.819 | 0.582 | 0.681 | 0.750 |
| 8 | Naive Bayes | Low | Stratified | 0.689 | 0.782* | 0.599 | 0.678 | n/a |
| 9 | KNN | Low | Stratified | 0.641 | 0.672* | 0.676 | 0.674 | n/a |
| 10 | XGBoost + SelectPercentile (82 features) | High | Stratified | 0.701 | 0.841 | 0.560 | 0.672 | 0.762 |
| 11 | Tuned LSTM (seq_len=8, grouped) | Advanced | Grouped contiguous | 0.617 | 0.381 | 0.022 | 0.041 | 0.516 |
| 12 | Tuned 1D-CNN (seq_len=8, grouped) | Advanced | Grouped contiguous | 0.620 | 0.392 | 0.010 | 0.019 | 0.505 |
| — | *Reference: always predict "late"* | — | — | *0.548* | *0.548* | *1.000* | *0.708* | *0.500* |

### 2.1 Best model in each tier

| Tier | Best model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| Low complexity | Decision Tree | **0.829** | 0.845* | **0.841** | **0.843** | n/a |
| High level | XGBoost + SelectFromModel | 0.715 | 0.849 | 0.584 | 0.692 | **0.808** |
| Advanced level | Tuned Dense NN (MLP) | 0.720 | **0.850** | 0.594 | 0.699 | 0.779 |

## 3. Findings

1. **The Decision Tree (low tier) scores highest** on every metric the tiers share. Its accuracy is 0.829, against 0.720 for the Tuned Dense NN and 0.715 for XGBoost, and its F1 is 0.843, against 0.699 and 0.692. On the same test orders it misses 3,138 late orders. The Tuned Dense NN misses about 8,000, and XGBoost about 8,200. Section 4 explains why this lead may come from its features rather than the algorithm.
2. **XGBoost and the neural networks perform almost the same.** On the same test orders and with similar feature sets, the best XGBoost model and the Tuned Dense NN are within 0.5 points of accuracy and 0.01 of F1. **XGBoost has the best ROC-AUC of all models** (0.808 vs 0.779), so it is the best at ranking late orders above on-time ones. With a tuned decision threshold it may overtake the neural network.
3. **The XGBoost and neural-network models are cautious.** Their precision is high (0.82–0.86) but their recall is low (0.56–0.59). When they predict "late" they are usually right, but they miss about 4 in 10 late orders. The Decision Tree is balanced, with precision and recall both about 0.84.
4. **Only the Decision Tree beats the trivial "always late" F1.** Because 54.8% of orders are late, predicting "late" for every order already gives F1 = 0.708 (with accuracy 0.548). Every other model scores F1 between 0.672 and 0.699, below that reference. They do clearly beat it on accuracy (0.64–0.72 vs 0.548) and ROC-AUC (0.75–0.81 vs 0.50), so they have learned real signal, but **F1 alone overstates the differences between them**. Accuracy and ROC-AUC are more informative here.
5. **Feature selection matters for XGBoost.** SelectFromModel (Random Forest importance) keeps half the features and slightly beats the full set (ROC-AUC 0.808 vs 0.803). SelectPercentile (ANOVA) keeps shipping mode and payment type but drops location and order-value features, and loses about 4 points of ROC-AUC (0.762). Both methods rank **shipping mode** as the strongest predictor.
6. **More complexity did not mean better results.** Tuning the Dense NN improved it only slightly (ROC-AUC 0.776 → 0.779). The sequence models (LSTM, 1D-CNN) did not beat the tabular Dense NN or XGBoost, so the order of past orders adds little.
7. **The grouped sequence models failed.** The tuned LSTM and 1D-CNN with grouped windows have ROC-AUC of about 0.51 (no better than chance) and recall of 1–2%. The advanced-tier notebook attributes this to the grouped contiguous split, which makes the test period differ from the training period. These two rows should not be used as evidence of how well LSTM or CNN models perform.

## 4. Caution: the low tier used different features

The **high and advanced tiers** both remove IDs and personal data and use similar order, product, location and shipping features. The **low tier** keeps every numeric column apart from `Days for shipping (real)`. This includes ID columns (`Order Id`, `Order Item Id`, `Customer Id`, `Order Customer Id`, product, category and department IDs), `Latitude`/`Longitude` and zipcodes. It uses no text or date columns.

The new XGBoost results support this caution. XGBoost is an ensemble of 300 boosted trees and would normally match or beat a single decision tree trained on the same features. Instead, on the feature set without IDs, it reaches 0.715 accuracy against the Decision Tree's 0.829 on the same test orders. This suggests that **most of the Decision Tree's lead comes from the extra columns, especially the IDs, rather than from the algorithm**. Order IDs can act as a stand-in for when an order was placed, and a tree can split on them easily.

To confirm this, **re-run the low-complexity models on the high-level tier's feature set** (or XGBoost on the low tier's) and compare again on the same split. Until then, the fairest comparison between algorithms is **XGBoost vs the Dense NN**, which use comparable features.

## 5. Effect of data leakage (low tier)

The low tier also re-ran its models with the leaking column `Days for shipping (real)` included. This column is only known after the order ships.

| Model | F1 without leak | F1 with leak | Change | Accuracy without leak | Accuracy with leak | Change |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0.674 | 0.907 | +0.233 | 0.641 | 0.894 | +0.253 |
| Naive Bayes | 0.678 | 0.937 | +0.259 | 0.689 | 0.928 | +0.239 |
| Decision Tree | 0.843 | 0.979 | +0.136 | 0.829 | 0.978 | +0.149 |

One leaking column lifts every model to F1 above 0.90. The high-level notebook's leakage check explains why: `Late_delivery_risk` equals "real shipping days > scheduled shipping days" for 97.55% of orders. These scores are unrealistic and **must not be used** in the comparison. They show why every tier removed leaking columns (`Days for shipping (real)`, `Delivery Status`, `Order Status`, and the actual shipping date in the high and advanced tiers).

## 6. Overall summary

* **Highest scores:** the **Decision Tree** (low complexity), with accuracy 0.829 and F1 0.843. This result probably depends on the ID columns it uses (Section 4).
* **Best ranking ability:** **XGBoost + SelectFromModel** (high level), with ROC-AUC 0.808, the highest of all models, using 82 of 164 features.
* **Best neural network:** the **Tuned Dense NN** (advanced level), with accuracy 0.720, F1 0.699 and ROC-AUC 0.779. It is about as accurate as XGBoost on the same test orders.
* **On comparable features, the ensemble and the neural network are about equal.** XGBoost ranks orders better (higher ROC-AUC), while the Dense NN has a slightly higher accuracy and F1 at the default threshold. XGBoost is also faster to train and gives feature-importance scores, which makes it easier to explain.
* **All tiers' models except the Decision Tree favour precision over recall** at the default 0.5 threshold.

## 7. Next steps for a fairer comparison

1. **Use the same feature set in all three tiers** (Section 4), so the comparison measures the models rather than the features. The high-level tier's 25 features are a good common set.
2. **Record the same metrics in every tier.** The low tier has no precision or ROC-AUC column. Adding ROC-AUC (and PR-AUC) everywhere would allow comparisons that do not depend on a single decision threshold.
3. **Tune the decision threshold.** XGBoost and the neural networks would gain recall from a threshold below 0.5, which is likely more useful for warning customers about late orders.
4. **Add date features to the high-level tier** (order month, day of week, hour), as the advanced tier does.
