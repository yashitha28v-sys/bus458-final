# BUS 458 Final - Section 6: loan approval predictor + lender routing
import streamlit as st
import pandas as pd
import joblib
import pickle
from pathlib import Path

MODEL_FILES = ["my_model.pkl", "loan_approval_model.pkl"]
THRESHOLD = 0.50  # cutoff from Section 3.3 (see note above)
PAYOUT = {"A": 250, "B": 350, "C": 150}

REASONS = ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
           "home_improvement", "major_purchase", "other"]
EMP_STATUS = ["full_time", "part_time", "unemployed"]
EMP_SECTOR = ["communication_services", "consumer_discretionary", "consumer_staples",
              "energy", "financials", "health_care", "industrials",
              "information_technology", "materials", "real_estate", "utilities", "Unknown"]

@st.cache_resource
def load_model():
    here = Path(__file__).parent  # folder that holds app.py
    for name in MODEL_FILES:
        path = here / name
        if path.exists():
            try:
                with open(path, "rb") as f:
                    return pickle.load(f), name
            except Exception:
                try:
                    return joblib.load(path), name
                except Exception:
                    continue
    return None, None


def prepare(raw: pd.DataFrame, feature_cols) -> pd.DataFrame:
    """Same preprocessing as the notebook: one-hot encode, then line the
    columns up with the ones the model was trained on (missing dummies = 0)."""
    X = pd.get_dummies(raw)
    return X.reindex(columns=feature_cols, fill_value=0).astype(float)


def approval_prob(model, feature_cols, applicant: dict) -> float:
    X = prepare(pd.DataFrame([applicant]), feature_cols)
    return float(model.predict_proba(X)[0, 1])

st.set_page_config(page_title="Loan Approval Predictor", page_icon=":material/credit_card:", layout="centered")
st.title("Loan Approval Predictor")
st.caption("BUS 458 Final: predicts the chance a personal loan application is approved "
           "and recommends the lender with the highest expected payout.")

model, model_name = load_model()
if model is None:
    st.error("No model file found. Put my_model.pkl in the same folder as app.py.")
    st.stop()
if not hasattr(model, "feature_names_in_"):
    st.error("This model has no saved column names. Re-fit it on a pandas DataFrame "
             "(after pd.get_dummies) and save it again.")
    st.stop()
feature_cols = list(model.feature_names_in_)

with st.form("applicant"):
    st.subheader("Applicant details")
    c1, c2 = st.columns(2)
    with c1:
        fico = st.slider("FICO score", 300, 850, 650)
        income = st.number_input("Monthly gross income ($)", 0.0, 100000.0, 5000.0, step=100.0)
        housing = st.number_input("Monthly housing payment ($)", 0.0, 50000.0, 1500.0, step=50.0)
        loan = st.number_input("Requested loan amount ($)", 1000.0, 2500000.0, 50000.0, step=1000.0)
    with c2:
        reason = st.selectbox("Reason for loan", REASONS)
        status = st.selectbox("Employment status", EMP_STATUS)
        sector = st.selectbox("Employment sector", EMP_SECTOR)
        bankrupt = st.radio("Ever bankrupt or foreclosed?", ["No", "Yes"], horizontal=True)
        lender = st.selectbox("Lender applied to", list(PAYOUT))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    applicant = {
        "Reason": reason,
        "Requested_Loan_Amount": loan,
        "FICO_score": fico,
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
        "Lender": lender,
    }

    # 1) Prediction for the lender chosen
    p = approval_prob(model, feature_cols, applicant)
    approved = p >= THRESHOLD
    st.subheader("Prediction")
    m1, m2 = st.columns(2)
    m1.metric(f"Approval probability (Lender {lender})", f"{p:.1%}")
    m2.metric("Decision", "Approve" if approved else "Deny", help=f"Cutoff = {THRESHOLD:.2f}")
    if approved:
        st.success(f"Likely approved by Lender {lender}.")
    else:
        st.warning(f"Likely denied by Lender {lender}.")
    rows = []
    for l, pay in PAYOUT.items():
        pl = approval_prob(model, feature_cols, {**applicant, "Lender": l})
        rows.append({"Lender": l, "Payout ($)": pay,
                     "Approval probability": pl, "Expected payout ($)": pl * pay})
    rec = pd.DataFrame(rows).sort_values("Expected payout ($)", ascending=False)
    best = rec.iloc[0]

    st.subheader("Lender recommendation")
    st.info(f"Route to **Lender {best['Lender']}**: expected payout "
            f"**${best['Expected payout ($)']:.2f}** "
            f"({best['Approval probability']:.1%} chance x ${best['Payout ($)']}).")
    st.dataframe(
        rec.style.format({"Approval probability": "{:.1%}",
                          "Expected payout ($)": "${:.2f}",
                          "Payout ($)": "${:,.0f}"}),
        hide_index=True, width="stretch",
    )

st.divider()
st.caption(f"Model: {type(model).__name__} loaded from {model_name} "
           f"{len(feature_cols)} input features - cutoff {THRESHOLD:.2f}")
