
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
url = "https://raw.githubusercontent.com/Sainathmudigonda/Student-Result-Analysis/main/student_exam_scores.csv"

df = pd.read_csv(url)

# Input and output
x = df[["hours_studied", "sleep_hours", "previous_scores"]]
y = df["exam_score"]

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Linear Regression
model = LinearRegression()
model.fit(x_train, y_train)

# Streamlit website
st.title("Student Exam Score Prediction")

st.write("Enter Student Details")

hours = st.number_input("Enter Study Hours", min_value=0.0)

sleep = st.number_input("Enter Sleep Hours", min_value=0.0)

previous = st.number_input("Enter Previous Score", min_value=0.0)

# Prediction
if st.button("Predict"):

    student = pd.DataFrame([{
        "hours_studied": hours,
        "sleep_hours": sleep,
        "previous_scores": previous
    }])

    result = model.predict(student)

    st.success(f"Predicted Exam Score: {result[0]:.2f}")
  
