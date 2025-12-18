
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Car Crash Data Analysis", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_excel("Soal Car Crash (2).xlsx")
    if "Columns:" in df.columns:
        df = df.drop(columns=["Columns:"])
    df["speeding_alcohol_interaction"] = df["speeding"] * df["alcohol"]
    df["loss_premium_ratio"] = df["ins_losses"] / df["ins_premium"]
    df["not_distracted_pct"] = (df["not_distracted"] / df["total"]) * 100
    return df

df = load_data()

st.sidebar.title("Navigation")
menu = st.sidebar.radio("Menu", ["Data Overview", "EDA", "Regression", "Prediction"])

if menu == "Data Overview":
    st.title("Dataset Overview")
    st.dataframe(df)

elif menu == "EDA":
    st.title("EDA")
    fig, ax = plt.subplots()
    sns.histplot(df["total"], kde=True, ax=ax)
    st.pyplot(fig)

elif menu == "Regression":
    X = df.drop(columns=["total", "abbrev"])
    y = df["total"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    st.write("MAE:", mean_absolute_error(y_test, y_pred))
    st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    st.write("R2:", r2_score(y_test, y_pred))

elif menu == "Prediction":
    speeding = st.slider("Speeding", 0.0, 25.0, 5.0)
    alcohol = st.slider("Alcohol", 0.0, 15.0, 5.0)
    not_distracted = st.slider("Not Distracted", 0.0, 30.0, 10.0)
    no_previous = st.slider("No Previous", 0.0, 25.0, 10.0)
    ins_premium = st.slider("Insurance Premium", 500.0, 1500.0, 800.0)
    ins_losses = st.slider("Insurance Losses", 50.0, 300.0, 150.0)
    not_distracted_pct = st.slider("Not Distracted %", 0.0, 100.0, 60.0)

    X = df.drop(columns=["total", "abbrev"])
    y = df["total"]
    model = LinearRegression()
    model.fit(X, y)

    input_data = np.array([[
        speeding, alcohol, not_distracted, no_previous,
        ins_premium, ins_losses,
        speeding * alcohol,
        ins_losses / ins_premium,
        not_distracted_pct
    ]])

    pred = model.predict(input_data)
    st.success(f"Predicted Total Accidents: {pred[0]:.2f}")
