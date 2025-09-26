import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model and scaler
try:
    improved_model = joblib.load('improved_model.pkl')
    scaler = joblib.load('scaler.pkl')
except FileNotFoundError:
    st.error("Error: Model or scaler file not found. Please ensure 'improved_model.pkl' and 'scaler.pkl' are in the same directory.")
    st.stop() # Stop the app if files are not found

st.title('Customer Churn Prediction')

# 1. Add brief description of the task and model
st.markdown("""
This application predicts whether a bank customer is likely to leave (churn) or be retained.
The prediction is based on a Logistic Regression model trained on historical customer data.
""")

st.write('Enter customer details below to get a churn prediction.')

# Create input fields for features
credit_score = st.number_input('Credit Score', min_value=350, max_value=850, value=650)
age = st.number_input('Age', min_value=18, max_value=92, value=38)
tenure = st.number_input('Tenure (Years with bank)', min_value=0, max_value=10, value=5)
balance = st.number_input('Account Balance', min_value=0.0, value=76000.0)
num_of_products = st.number_input('Number of Products', min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox('Has Credit Card?', options=[0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
is_active_member = st.selectbox('Is Active Member?', options=[0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=100000.0)
geography = st.selectbox('Geography', options=['France', 'Germany', 'Spain'])
gender = st.selectbox('Gender', options=['Female', 'Male'])

# Prediction button
if st.button('Predict Churn'):
    # 1. Collect input values into a dictionary
    input_data = {
        'CreditScore': credit_score,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary,
        'Geography': geography,
        'Gender': gender
    }

    # 2. Create a DataFrame from input values
    input_df = pd.DataFrame([input_data])

    # 3. Apply one-hot encoding to categorical features
    input_df = pd.get_dummies(input_df, columns=['Geography', 'Gender'], drop_first=True)

    # 4. Apply scaling to numerical features
    numerical_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    # Ensure columns exist before scaling
    cols_to_scale = [col for col in numerical_cols if col in input_df.columns]
    input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])


    # 5. Ensure columns are in the same order as training data
    # Reconstruct the expected columns based on the training process:
    expected_columns = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
                        'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
                        'Geography_Germany', 'Geography_Spain', 'Gender_Male'] # Based on drop_first=True

    # Add missing dummy columns with default value 0
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns to match the training data order
    input_df = input_df[expected_columns]


    # 6. Predict churn probability and class
    churn_probability = improved_model.predict_proba(input_df)[:, 1][0] # Probability of the positive class (churn=1)
    churn_prediction = improved_model.predict(input_df)[0] # Binary prediction

    # 7. Display the prediction result and explanation
    st.subheader("Prediction Results:")

    # 2. Explain what the churn prediction result signifies
    if churn_prediction == 1:
        st.error(f"Prediction: This customer is **Likely to Churn**.")
        st.markdown("This means the model predicts that this customer has a high probability of closing their bank account based on the provided information.")
    else:
        st.success(f"Prediction: This customer is **Likely Retained**.")
        st.markdown("This means the model predicts that this customer is likely to remain with the bank based on the provided information.")

    # 3. Explain the churn probability score
    st.info(f"Probability of Churn: {churn_probability:.2f}")
    st.markdown(f"This score ({churn_probability:.2f}) represents the model's confidence in its prediction. A score closer to 1.0 indicates a higher likelihood of churn, while a score closer to 0.0 indicates a lower likelihood.")

    # 4. Briefly mention influential factors
    st.subheader("Factors Influencing Churn:")
    st.markdown("""
    Based on the model analysis, some of the factors that tend to have a significant impact on a customer's likelihood to churn include:
    - **Age:** Older customers tend to be more likely to churn.
    - **Number of Products:** Customers with a higher number of bank products (especially 3 or 4) are more likely to churn.
    - **Is Active Member:** Active members are less likely to churn than inactive members.
    - **Geography:** Customers from certain countries (like Germany) show a higher propensity to churn.
    - **Account Balance:** Surprisingly, customers with higher balances can sometimes be more likely to churn.
    """)
