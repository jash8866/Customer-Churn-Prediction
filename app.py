#Gender -> 1:Female  0:MALE
#Churn  -> 1:Yes     0:No
# x==params   y== predicting what
#Scaler is exported as scaler.pkl
# Model is exported as model.pkl
# order of X :['Age', 'Gender', 'Tenure', 'MonthlyCharges']

import streamlit as st
import joblib 
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")


st.title("Churn prediction app")

st.divider()

st.write("Please enter the Values and Hit the predict button.")

st.divider()

age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)

tenure = st.number_input("Enter Tenure",min_value=0,max_value=130, value=10)

monthlycharge = st.number_input("Enter Monthly charge",min_value=30,max_value=450)

gender = st.selectbox("Enter the Gender",["Male","Female"])

st.divider()

predictbutton=st.button("Predict!")
if predictbutton:
    gender_selected=1 if gender =="Female" else 0
    x=[age,gender_selected,tenure,monthlycharge]

    x1=np.array(x)
    x_array = scaler.transform([x1])

    prediction = model.predict(x_array)[0]

    pred = "Yes" if prediction==1 else "No"
    st.write(f"Predictedd :{pred}")

else:
    st.write("Please enter the values and use predict button")




    