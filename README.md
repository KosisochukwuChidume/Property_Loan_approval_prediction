# Property_Loan_approval_prediction
A machine learning property loan approval prediction model that analyses applicant data to predict loan approval probability  and eligibility. it supports  data-driven lending decisons.
## Dataset
-Source: [Loan Status Prediction](https://www.kaggle.com/datasets/bhavikjikadara/loan-status-prediction)
-License: see the license listed on the source page.
_381 applicants after Cleaning. Target is 'Loan_Status' (approved = 1, rejected = 0)
-Modifications: filled missing values, added a missing_credit_history flag, and created features (Total income, Loan to Income, EMI, log-transformed income and loan amount).

## Workflow
1. Cleaning and fixing missing values.
2. Exploration by checking of targets (approval rate by category).
3. Feature engineering.
4. Encoding texts to numbers.
5. Splitting data into test and train.
6. Logistic Regression and Random Forest with class weights.
7. Evaluation with confusion matrix, precision, recall, F1, AUC
8. Probability cut off tuning.
9. 5-fold stratified cross-validation.

## Results (5-folds cross-validation)
|Model | AUC | F1 (approvals) |
| --- | --- | --- |
| Random forest | 0.81 | 0.89 |
| Logistic regression | 0.78 | 0.85|

Final Model: Random Forest with 0.65 cutoff (rejection recall about 0.60, rejection precision about 0.67, accuracy about 0.80

### Key findings
-Credit history is the strongest predictor of approval.

-income-based features (loan to income, Total income) come next.

-Gender, education and marital status rank low in importance

## Example Predition
Applicant: income 6000, c0-applicant 2000, loan 120, term 360, good credit history
Results: approval probability 0.68 >>> Approved (borderline).

## Limitations
-Small dataset (381 rows), so results can always shift with different data.

-The cutoff was chosen on the same cross-validated predictions, so the numbers are slightly optimistic. 

-The model still misses about 40% of risky applicants.

-it learns from past which may contain bias. Review features like gender and marital status before any real use.

## How to run
'''bash
pip install pandas numpy scikit-learn matplotlib jupyter notebook "Property_loan_prediction. ipynb"
'''

## License 
Code is released under the MLT License. The dataset belongs to its original authors and it is used under its own liscense.
