import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.title("Student Exam Score Prediction")

url = "https://raw.githubusercontent.com/Sainathmudigonda/Student-Result-Analysis/main/student_exam_scores.csv"

df = pd.read_csv(url)

st.write(df.head())
st.write(df.isnull())
st.write(df.describe())
st.write(df.info())
st.write(df.duplicated())

x = df[["hours_studied", "sleep_hours", "previous_scores"]]
y = df["exam_score"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

fig, ax = plt.subplots()
sns.histplot(data=df, ax=ax)
st.pyplot(fig)

fig, ax = plt.subplots()
sns.scatterplot(
    data=df,
    x="hours_studied",
    y="exam_score",
    ax=ax
)
st.pyplot(fig)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

hours = st.number_input("Enter study hours:")

sleep = st.number_input("Enter sleep hours:")

previous = st.number_input("Enter previous score:")

if st.button("Predict"):

    student = pd.DataFrame([{
        "hours_studied": hours,
        "sleep_hours": sleep,
        "previous_scores": previous
    }])

    result = model.predict(student)

    st.write(result)
 
