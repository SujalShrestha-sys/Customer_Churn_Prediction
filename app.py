import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ---------- Load the data and train the models ----------
# @st.cache_resource means this runs only once, not on every click
@st.cache_resource
def train_models():
    df = pd.read_csv("dataset.csv")
    df["SeniorCitizen"] = df["SeniorCitizen"].replace({0: "No", 1: "Yes"})

    # Same steps as in the notebook
    features = df.drop(columns=["customerID", "TotalCharges", "Churn"])
    X = pd.get_dummies(features, drop_first=True)
    y = df["Churn"].map({"Yes": 1, "No": 0})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "SVM": SVC(class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    }

    # Train each model and collect its scores
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append([name, accuracy_score(y_test, pred), precision_score(y_test, pred),
                     recall_score(y_test, pred), f1_score(y_test, pred)])

    results = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
    return features, X.columns, scaler, models["Logistic Regression"], results


features, model_columns, scaler, model, results = train_models()

# ---------- The page ----------
st.set_page_config(page_title="Customer Churn Predictor")
st.title("Customer Churn Predictor")
st.write("Fill in a customer's details to see if they are likely to leave.")

predict_tab, compare_tab = st.tabs(["Predict", "Compare models"])

with predict_tab:
    customer = {}
    yes_no = ["No", "Yes"]

    st.subheader("About the customer")
    left, right = st.columns(2)
    customer["gender"] = left.selectbox("Gender", ["Female", "Male"])
    customer["SeniorCitizen"] = right.selectbox("Senior citizen", yes_no)
    customer["Partner"] = left.selectbox("Has a partner", yes_no)
    customer["Dependents"] = right.selectbox("Has dependents", yes_no)

    st.subheader("Account")
    left, right = st.columns(2)
    customer["tenure"] = left.slider("Months with the company", 0, 72, 12)
    customer["MonthlyCharges"] = right.slider("Monthly charges ($)", 18.0, 120.0, 70.0)
    customer["Contract"] = left.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    customer["PaperlessBilling"] = right.selectbox("Paperless billing", yes_no)
    customer["PaymentMethod"] = st.selectbox("Payment method", sorted(features["PaymentMethod"].unique()))

    st.subheader("Services")
    left, right = st.columns(2)

    customer["PhoneService"] = left.selectbox("Phone service", ["Yes", "No"])
    if customer["PhoneService"] == "Yes":
        customer["MultipleLines"] = right.selectbox("Multiple lines", yes_no)
    else:
        customer["MultipleLines"] = "No phone service"

    customer["InternetService"] = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    extras = {
        "OnlineSecurity": "Online security",
        "OnlineBackup": "Online backup",
        "DeviceProtection": "Device protection",
        "TechSupport": "Tech support",
        "StreamingTV": "Streaming TV",
        "StreamingMovies": "Streaming movies",
    }
    left, right = st.columns(2)
    for number, (column, label) in enumerate(extras.items()):
        side = left if number % 2 == 0 else right
        if customer["InternetService"] == "No":
            customer[column] = "No internet service"
        else:
            customer[column] = side.selectbox(label, yes_no)

    if st.button("Predict", type="primary"):
        # Turn the answers into the same columns the model was trained on
        row = pd.get_dummies(pd.DataFrame([customer]))
        row = row.reindex(columns=model_columns, fill_value=0)
        row = scaler.transform(row)

        score = model.predict_proba(row)[0][1]  # a number from 0 to 1

        if score >= 0.5:
            st.error(f"Likely to leave (risk score: {score:.0%})")
        else:
            st.success(f"Likely to stay (risk score: {score:.0%})")
        st.caption("The risk score is for ranking customers. It is not the exact chance of leaving, "
                   "because the model gives extra weight to churners.")

with compare_tab:
    st.write("Scores on 20% of customers that the models did not see during training.")
    st.dataframe(results.round(3), hide_index=True)
    st.bar_chart(results, x="Model", y=["Accuracy", "Precision", "Recall", "F1"], stack=False,
                 horizontal=True, height=450, x_label="Model", y_label="Score")
    st.caption("The Predict tab uses Logistic Regression.")
