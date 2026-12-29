# Credit Wise Loan Approval System

A Streamlit demonstration app built around the trained Naive Bayes model from the
`Credit_Wise_Loan_Approval_System.ipynb` notebook.

## Project files

- `app.py` — Streamlit user interface and prediction logic.
- `model_bundle.pkl` — saved model and preprocessing objects created in the notebook.
- `Credit_Wise_Loan_Approval_System.ipynb` — original model development notebook.
- `loan_approval_data.csv` — dataset used by the notebook (only include it in a public repository if you have permission to share it).
- `requirements.txt` — Python dependencies.

## Run locally

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Make sure `app.py` and `model_bundle.pkl` are in the same folder.

3. Start the app:

   ```bash
   streamlit run app.py
   ```

## Important

This is an academic/demo prediction project. Its output is not a real lending decision
and should not be used as the sole basis for financial decisions.
