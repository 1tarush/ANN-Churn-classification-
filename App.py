import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import pandas as pd
import pickle

model = tf.keras.models.load_model("ann_model.keras")

with open("label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

st.title("Customer Churn Prediction")
# Customer input fields
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", min_value=18, max_value=100, value=35)
tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
num_of_products = st.selectbox("Number of Products", [1, 2, 3, 4])
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=60000.0
)
# Prepare input data using Pandas
new_customer = pd.DataFrame({
    'CreditScore': [credit_score],
    'Geography': [geography],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

st.subheader("Customer Input Data")
st.write(new_customer)

# Encode Gender
new_customer['Gender'] = label_encoder_gender.transform(
    new_customer['Gender']
)
# Encode Geography
geo_encoded = onehot_encoder_geo.transform(
    new_customer[['Geography']]
).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)

# Combine encoded columns with customer data
new_customer = pd.concat(
    [new_customer.drop('Geography', axis=1), geo_encoded_df],
    axis=1
)

st.subheader("Encoded Customer Data")
st.write(new_customer)

new_customer = new_customer[[
    'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance',
    'NumOfProducts', 'HasCrCard', 'IsActiveMember',
    'EstimatedSalary', 'Geography_France',
    'Geography_Germany', 'Geography_Spain'
]]
# Scale the input data
new_customer_scaled = scaler.transform(new_customer)

# Predict churn
prediction = model.predict(new_customer_scaled)

churn_probability = prediction[0][0]

st.subheader("Churn Prediction")

st.write(f"Churn Probability: {churn_probability:.2%}")

if churn_probability > 0.5:
    st.warning("This customer is likely to leave the bank.")
else:
    st.success("This customer is likely to stay with the bank.")