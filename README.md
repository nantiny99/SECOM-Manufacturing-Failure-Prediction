# SECOM-Manufacturing-Failure-Prediction

## Project Overview
This project analyzes the SECOM semiconductor manufacturing dataset focuses on predicting rare process failures using high-dimensional sensor data.

The dataset is highly imbalanced, noisy, and contains extensive missing values, which better reflects industrial machine learning rather than a curated benchmark. The focus of this project is not maximizing accuracy, but building a robust, interpretable pipeline that prioritizes detection of rare failures and highlights tradeoffs.

## Problem Statement
In semiconductor manufacturing, defective units are rare but expensive. Major challenges include:
- Detecting rare failures (~6–7% of samples)
- Modeling hundreds of correlated sensor measurements
- Handling missing and noisy data
- Avoiding misleading evaluation metrics such as accuracy

The target variable (`Pass/Fail`) indicates whether a production run resulted in failure.

## Dataset Summary
- Observations: 1,567 production runs
- Features: 592 total columns
  - ~590 numeric sensor readings
  - 1 timestamp column (removed)
  - 1 binary target (`Pass/Fail`)
- Class distribution:
  - Pass: ~93%
  - Fail: ~7%

Due to this imbalance, accuracy is not an informative metric.

## Methodology
### Data Cleaning and Preprocessing
- Removed non-numeric timestamp feature
- Dropped sensor features with excessive missing values
- Applied median imputation to remaining numeric features
  - Robust to outliers and appropriate for sensor data

### Handling Class Imbalance
- Converted target to binary (0 = Pass, 1 = Fail)
- Used class-weighted Logistic Regression
- Evaluated using precision and recall for the failure class

### Feature Selection
#### Variance Threshold
- Removed near-constant (low-variance) sensor features
- Reduced noise and dimensionality
- Prevented trivial majority-class predictions

#### Principal Component Analysis (PCA)
- Retained 95% of total variance
- Addressed multicollinearity among sensors
- Significantly improved detection of failures

## Model Performance
### Baseline Model (No Feature Selection)

- High accuracy driven by majority-class predictions
- Failure recall: 0.00

### After Variance Threshold
- Failure recall improved to ~0.29
- Accuracy decreased as the model began detecting failures

### Final Model (PCA)

| Metric     | Pass (0) | Fail (1) |
|------------|----------|----------|
| Precision  | 0.94     | 0.12     |
| Recall     | 0.70     | 0.50     |
| F1-score   | 0.81     | 0.20     |

- 50% of failures detected
- Lower accuracy reflects an intentional tradeoff favoring failure detection

## Exploratory Cluster Analysis
- Applied K-Means clustering on PCA-transformed features
- Compared failure rates across clusters
- No single cluster dominated failure cases

Interpretation:
Failures arise from multiple overlapping operating conditions rather than a single failure-prone regime.

## Key Insights and Tradeoffs
- Accuracy is misleading for highly imbalanced datasets
- Feature selection and dimensionality reduction are critical in sensor-heavy domains
- Failure detection requires balancing recall against false positives
- Predictive signal is distributed across many correlated sensors

## Limitations
- No machine or tool identifiers available
- PCA reduces the interpretability of individual sensor contributions
- Linear model limits capture of nonlinear interactions

## Conclusion
This project demonstrates a practical end-to-end approach to industrial failure prediction:
- Robust preprocessing of noisy, incomplete data
- Imbalance-aware modeling and evaluation
- Meaningful improvements in failure detection
- Transparent discussion of limitations and tradeoffs

The focus is on practical modeling decisions and real-world applicability rather than metric optimization.

## Technologies Used
- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
