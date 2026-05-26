# Predictive-Maintenance-for-Industrial-Equipment-using-XGBoost
This project implements a Machine Learning solution for Predictive Maintenance in industrial manufacturing. Utilizing high-performance gradient boosting via **XGBoost**, the model predicts potential machine failures based on real-time sensor data (such as temperature, rotational speed, and torque), achieving an outstanding accuracy of 98.80%




## 🚀 Key Features
* **Advanced Gradient Boosting:** Implemented `XGBClassifier` optimized with `logloss` for high-precision hazard classification.
* **Robust Feature Engineering:** Prevented data leakage by dropping secondary breakdown indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) to evaluate the model's true predictive power on core sensor metrics.
* **Regex-based Data Sanitization:** Automated feature name cleaning using Regular Expressions (RegEx) to handle raw industrial dataset encodings smoothly.
* **Industrial Evaluation:** Fully evaluated via Confusion Matrix and Classification Report to balance high accuracy with high recall on critical failure events.

---

## 📊 Model Performance & Evaluation

The model was tested on a completely unseen test partition (20% of the dataset) and achieved the following results:
## Was used 2 collab code and just consider seperating

### 1. Overall Accuracy
```text
Accuracy: 98.80%

