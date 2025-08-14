import streamlit as st
import pandas as pd
import pickle

# Load model, encoders, and feature names
tree_model = pickle.load(open('decision_tree_model.pkl', 'rb'))
with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
feature_names = pickle.load(open('feature_names.pkl', 'rb'))

st.title("HR Employee Attrition Prediction")
st.markdown("Enter employee details to predict if they are likely to leave the company.")

# User input
Age = st.number_input("Age", min_value=18, max_value=60, value=30)
BusinessTravel = st.selectbox("Business Travel", ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'])
Department = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
DistanceFromHome = st.number_input("Distance From Home", min_value=1, max_value=30, value=10)
Education = st.selectbox("Education Level", [1, 2, 3, 4, 5])
EducationField = st.selectbox("Education Field", ['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Other', 'Human Resources'])
Gender = st.selectbox("Gender", ['Male', 'Female'])
JobRole = st.selectbox("Job Role", ['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'])
MaritalStatus = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced'])
MonthlyIncome = st.number_input("Monthly Income", min_value=1000, max_value=50000, value=5000)
NumCompaniesWorked = st.number_input("Number of Companies Worked", min_value=0, max_value=10, value=1)
TotalWorkingYears = st.number_input("Total Working Years", min_value=0, max_value=40, value=5)
YearsAtCompany = st.number_input("Years at Company", min_value=0, max_value=40, value=3)
JobSatisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
EnvironmentSatisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4])
WorkLifeBalance = st.selectbox("Work Life Balance", [1, 2, 3, 4])
OverTime = st.selectbox("OverTime", ['Yes', 'No'])

# Create input dataframe
input_dict = {
    'Age': Age,
    'BusinessTravel': BusinessTravel,
    'Department': Department,
    'DistanceFromHome': DistanceFromHome,
    'Education': Education,
    'EducationField': EducationField,
    'Gender': Gender,
    'JobRole': JobRole,
    'MaritalStatus': MaritalStatus,
    'MonthlyIncome': MonthlyIncome,
    'NumCompaniesWorked': NumCompaniesWorked,
    'TotalWorkingYears': TotalWorkingYears,
    'YearsAtCompany': YearsAtCompany,
    'JobSatisfaction': JobSatisfaction,
    'EnvironmentSatisfaction': EnvironmentSatisfaction,
    'WorkLifeBalance': WorkLifeBalance,
    'OverTime': OverTime
}
input_data = pd.DataFrame([input_dict])

# Define mappings for categorical columns based on encoder classes
categorical_mappings = {
    'BusinessTravel': {
        'Non-Travel': 0,
        'Travel_Rarely': 1,
        'Travel_Frequently': 2
    },
    'Department': {
        'Sales': 2,
        'Research & Development': 1,
        'Human Resources': 0
    },
    'EducationField': {
        'Life Sciences': 1,
        'Medical': 3,
        'Marketing': 2,
        'Technical Degree': 5,
        'Other': 4,
        'Human Resources': 0
    },
    'Gender': {
        'Male': 1,
        'Female': 0
    },
    'JobRole': {
        'Sales Executive': 7,
        'Research Scientist': 6,
        'Laboratory Technician': 2,
        'Manufacturing Director': 4,
        'Healthcare Representative': 0,
        'Manager': 3,
        'Sales Representative': 8,
        'Research Director': 5,
        'Human Resources': 1
    },
    'MaritalStatus': {
        'Single': 2,
        'Married': 1,
        'Divorced': 0
    },
    'OverTime': {
        'Yes': 1,
        'No': 0
    }
}

# Encode categorical features by mapping strings to integers
categorical_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
for col in categorical_cols:
    try:
        # Map the string input to the corresponding integer
        input_value = input_data[col].iloc[0]
        if input_value not in categorical_mappings[col]:
            st.error(f"Invalid value for {col}: {input_value}. Expected one of {list(categorical_mappings[col].keys())}")
            st.stop()
        input_data[col] = categorical_mappings[col][input_value]
        # Apply encoder (expects integer input)
        input_data[col] = encoders[col].transform(input_data[col].astype(int))
    except Exception as e:
        st.error(f"Error encoding {col}: {str(e)}")
        st.stop()

# Ensure all features exist and match training order
for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[feature_names]

# Prediction
if st.button("Predict Attrition"):
    try:
        prediction = tree_model.predict(input_data)
        result = "Yes" if prediction[0] == 1 else "No"
        st.success(f"Will the employee leave? {result}")
        st.balloons()
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")