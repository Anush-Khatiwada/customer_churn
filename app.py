
import streamlit as st
import pandas as pd
import joblib

# --- 1. Page Configuration ---
st.set_page_config(page_title="ChurnGuard AI", page_icon="🛡️", layout="wide")

# --- 2. Load the Model and Columns ---
@st.cache_resource
def load_model():
    model = joblib.load('churn_model.pkl')
    columns = joblib.load('model_columns.pkl')
    return model, columns

try:
    model, model_columns = load_model()
except FileNotFoundError:
    st.error("⚠️ Model files not found! Please run `train.py` first to generate 'churn_model.pkl' and 'model_columns.pkl'.")
    st.stop()

# --- 3. UI Header ---
st.title("🛡️ ChurnGuard AI")
st.caption("Predict customer churn risk and identify at-risk accounts using Machine Learning.")
st.divider()

# --- 4. Input Form ---
# --- 4. Input Form ---
st.header("📝 Customer Details")
col1, col2, col3 = st.columns(3)

with col1:
    # Changed to number_input for manual typing
    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=12, step=1, help="How long the customer has been with us.")
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=50.0, step=0.05, format="%.2f")
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=500.0, step=1.0, format="%.2f")

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment_method = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])

with col3:
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

# --- 5. Prediction Logic ---
if st.button("🚀 Predict Churn Risk", use_container_width=True, type="primary"):
    # 5a. Create a DataFrame from the user's input
    # Note: Column names must match the original IBM dataset EXACTLY before get_dummies()
    input_data = pd.DataFrame({
        'Tenure Months': [tenure],
        'Monthly Charges': [monthly_charges],
        'Total Charges': [total_charges],
        'Contract': [contract],
        'Internet Service': [internet_service],
        'Payment Method': [payment_method],
        'Tech Support': [tech_support],
        'Online Security': [online_security],
        'Paperless Billing': [paperless_billing],
        # We add dummy defaults for other features the model might expect
        'Gender': ['Male'], 
        'Senior Citizen': ['No'], 
        'Partner': ['No'], 
        'Dependents': ['No'],
        'Phone Service': ['Yes'],
        'Multiple Lines': ['No'],
        'Online Backup': ['No'],
        'Device Protection': ['No'],
        'Streaming TV': ['No'],
        'Streaming Movies': ['No']
    })
    
    # 5b. One-Hot Encode the input (just like in train.py)
        # 5b. One-Hot Encode the input
    # CRITICAL FIX: Do NOT use drop_first=True here! 
    # With only 1 row of data, drop_first accidentally drops the user's actual selection.
    input_encoded = pd.get_dummies(input_data)
    
    # 5c. CRITICAL STEP: Ensure the input has the EXACT same columns as the training data
    # If a column is missing (because the user didn't select it), add it with a value of 0
    input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # 5d. Make the prediction
    prediction = model.predict(input_aligned)[0]
    probability = model.predict_proba(input_aligned)[0][1] # Probability of class 1 (Churn)
    
    # --- 6. Display Results ---
       # --- 6. Display Results ---
    st.divider()
    st.header("📊 Prediction Results")
    
    col_res1, col_res2 = st.columns([1, 2])
    
    with col_res1:
        if prediction == 1:
            st.error("🚨 High Risk")
        else:
            st.success("✅ Safe Customer")
            
    with col_res2:
        st.metric(label="Churn Probability", value=f"{probability * 100:.1f}%")
        # Display a visual progress bar for the risk
        st.progress(probability, text=f"Risk Level")
        
    st.divider()
    
    # --- 7. SHAP Explainability ---
     # --- 7. SHAP Explainability ---
    st.header("🔍 Why did the model predict this?")
    st.caption("Below is a SHAP waterfall chart. Red bars push the customer TOWARDS churning. Blue bars push them TOWARDS staying.")
    
    import shap
    import matplotlib.pyplot as plt
    
    # Calculate SHAP values for this specific customer
    with st.spinner("Calculating explainability..."):
        explainer = shap.TreeExplainer(model)
        
        # Modern SHAP API: Passing the DataFrame directly returns an Explanation object
        shap_explanation = explainer(input_aligned)
        
        # For binary classification, the explanation has shape (1, num_features, 2)
        # We want to explain class 1 (Churn), so we select index 0 (our 1 customer) and class 1.
        churn_explanation = shap_explanation[0, :, 1]
        
        # Create the SHAP Waterfall Plot
        plt.figure(figsize=(10, 4))
        shap.plots.waterfall(
            churn_explanation,
            max_display=10, # Show top 10 most impactful features
            show=False
        )
        # Display the plot in Streamlit
        st.pyplot(plt.gcf(), bbox_inches='tight')
        plt.clf() # Clear the figure for the next prediction
        
    st.divider()
    st.caption("💡 Note: Predictions are based on historical data patterns. Use alongside business context for best results.")