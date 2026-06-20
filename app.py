import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Title
st.title("Customer Churn Prediction Web App")

# Load Dataset
@st.cache_data
def load_data():

    df = pd.read_csv("customer_churn.csv")

    # Remove customerID
    df.drop("customerID", axis=1, inplace=True)

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Remove missing values
    df.dropna(inplace=True)

    # Label Encoding
    le = LabelEncoder()

    for column in df.columns:
        df[column] = le.fit_transform(
            df[column].astype(str)
        )

    return df

# Load data
df = load_data()

# Features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

# User Inputs
st.header("Enter Customer Details")

gender = st.selectbox("Gender", [0, 1])

SeniorCitizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

Partner = st.selectbox(
    "Partner",
    [0, 1]
)

Dependents = st.selectbox(
    "Dependents",
    [0, 1]
)

tenure = st.number_input("Tenure")

PhoneService = st.selectbox(
    "Phone Service",
    [0, 1]
)

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    [0, 1]
)

MonthlyCharges = st.number_input(
    "Monthly Charges"
)

TotalCharges = st.number_input(
    "Total Charges"
)

# Prediction Button
if st.button("Predict Churn"):

    input_data = [[
        gender,
        SeniorCitizen,
        Partner,
        Dependents,
        tenure,
        PhoneService,
        PaperlessBilling,
        MonthlyCharges,
        TotalCharges
    ]]

    # Fill remaining columns
    while len(input_data[0]) < X.shape[1]:
        input_data[0].append(0)

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("Customer May Churn")

    else:
        st.success("Customer Will Stay")
