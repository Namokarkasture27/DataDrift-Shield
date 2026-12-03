# DataDrift-Shield Diagnostic Report

**Experiment:** Synthetic drift experiment (`MonthlyCharges` in incoming batch increased by 20%)  
**Significance Level ($\alpha$):** 0.05  

---

### 1. Statistically Significant Drift Analysis ($\alpha = 0.05$)

Based on the measured Kolmogorov-Smirnov (KS) tests at a threshold of $\alpha = 0.05$:

* **`MonthlyCharges`**: **Statistically significant drift detected** (`drift_detected: true`).  
  * **KS Statistic:** 0.21026  
  * **p-value:** $1.160354111202883 \times 10^{-57}$ (well below $\alpha = 0.05$)
* **`tenure`**: **No statistically significant drift detected** (`drift_detected: false`).  
  * **KS Statistic:** 0.01711  
  * **p-value:** 0.7720033845776326
* **`TotalCharges`**: **No statistically significant drift detected** (`drift_detected: false`).  
  * **KS Statistic:** 0.03149  
  * **p-value:** 0.1041717048966835

---

### 2. Explanation of KS Statistics and P-Values in Plain Language

* **KS Statistic:** Measures the maximum vertical distance between the cumulative probability distributions of the baseline batch and the incoming batch. A larger KS statistic indicates a greater difference between the two feature distributions.  
  * `MonthlyCharges` exhibited the largest distance (0.21026), compared to minor differences in `TotalCharges` (0.03149) and `tenure` (0.01711).
* **P-Value:** Indicates the probability of observing a difference at least as large as the measured KS statistic if both data batches came from identical underlying distributions.  
  * A p-value smaller than 0.05 means the observed change is extremely unlikely to be random noise. For `MonthlyCharges`, the p-value ($1.16 \times 10^{-57}$) confirms that the incoming distribution significantly differs from the baseline. 
  * For `tenure` (0.772) and `TotalCharges` (0.104), the p-values exceed 0.05, meaning we fail to reject the null hypothesis of identical distributions.

---

### 3. SHAP Feature Contribution Insights

SHAP values quantify how strongly each feature drives the model's output values. The top contributing features by average absolute SHAP magnitude are:

1. `cat__Contract_Month-to-month`: **0.69698**
2. `num__tenure`: **0.42753**
3. `num__MonthlyCharges`: **0.25905**
4. `cat__OnlineSecurity_No`: **0.23417**
5. `cat__InternetService_Fiber optic`: **0.20205**
6. `num__TotalCharges`: **0.18421**
7. `cat__TechSupport_No`: **0.16883**
8. `cat__PaymentMethod_Electronic check`: **0.16733**
9. `cat__Contract_Two year`: **0.16368**
10. `cat__MultipleLines_No`: **0.12147**

**Key Takeaway:** `MonthlyCharges` is the 3rd most influential feature in the model's decision-making process (SHAP value = 0.25905). Because `MonthlyCharges` has undergone statistically significant distribution drift, the shift occurs in a feature that materially influences model outputs.

---

### 4. Scope of Conclusions

#### What CAN be concluded:
* Statistically significant input distribution drift occurred in `MonthlyCharges` as a result of the simulated 20% increase.
* `tenure` and `TotalCharges` did not exhibit statistically significant distribution shifts.
* `MonthlyCharges` is a high-priority feature for model predictions based on its SHAP importance ranking.

#### What CANNOT be concluded:
* **No performance degradation can be claimed.** Distribution drift is distinct from model performance loss (e.g., accuracy, F1-score, ROC-AUC). Because no ground-truth performance metrics were provided in this dataset, there is no evidence that model accuracy has declined.
* **No causal relationships can be inferred.** SHAP values measure model output contributions, not real-world causal mechanisms.
* **No live production status can be inferred.** This evaluation was performed on a static dataset with artificially injected drift, not live production traffic.

---

### 5. Pre-Retraining Assessment Requirements

Before determining if retraining is necessary, the following checks must be performed:

1. **Model Performance Evaluation:** Measure true predictive performance against ground-truth labels (if available) to determine if distribution drift has actually caused accuracy or error rate degradation.
2. **Upstream Data Validation:** Verify whether the observed 20% shift in `MonthlyCharges` represents a true environment change or a data pipeline anomaly/bug.
3. **Downstream Prediction Monitoring:** Analyze the impact of the shifted `MonthlyCharges` feature on output prediction distribution shifts.

*Note: In accordance with system limits, this diagnostic report does not autonomously approve or execute model retraining.*