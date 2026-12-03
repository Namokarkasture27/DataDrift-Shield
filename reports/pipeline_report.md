# DataDrift-Shield report (template)

## What changed
- **MonthlyCharges**: new data is different from training data (KS, p = 4.75e-67).

## Why it matters
- Top columns the model relies on: cat__Contract_Month-to-month, num__tenure, num__MonthlyCharges, cat__OnlineSecurity_No, cat__InternetService_Fiber optic, num__TotalCharges, cat__TechSupport_No, cat__PaymentMethod_Electronic check.
- If a drifted column is also an important column, the model may now be less reliable.

## What the system did
Challenger AUC on new data 0.8719 vs champion 0.8061; on original data 0.8470 vs 0.8434. The challenger is better on new data and still good on the original data. The model was replaced.