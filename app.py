import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# =========================
# APP TITLE
# =========================
st.set_page_config(page_title="Energy Forecasting App", layout="wide")

st.title("⚡ Energy Consumption Forecasting Using Machine Learning")
st.write("This app predicts household energy usage using Linear Regression.")

# =========================
# FILE UPLOAD
# =========================
uploaded_file = st.file_uploader("Upload Dataset (household_power_consumption.txt)", type=["txt"])

if uploaded_file is not None:

    # Load dataset
    data = pd.read_csv(uploaded_file, sep=';')

    st.subheader("📊 Raw Data Preview")
    st.dataframe(data.head())

    # =========================
    # DATA PREPROCESSING
    # =========================
    data = data.dropna()

    data['Date'] = pd.to_datetime(data['Date'], dayfirst=True)

    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day

    data['Global_active_power'] = pd.to_numeric(
        data['Global_active_power'], errors='coerce'
    )

    data = data.dropna()

    # =========================
    # FEATURES & TARGET
    # =========================
    X = data[['Year', 'Month', 'Day']]
    y = data['Global_active_power']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # =========================
    # MODEL TRAINING
    # =========================
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # =========================
    # METRICS
    # =========================
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    st.subheader("📈 Model Performance")
    st.write(f"**Mean Absolute Error:** {mae:.4f}")
    st.write(f"**Mean Squared Error:** {mse:.4f}")
    st.write(f"**Root Mean Squared Error:** {rmse:.4f}")

    # =========================
    # PLOT
    # =========================
    st.subheader("📉 Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(y_test.values[:100], label="Actual")
    ax.plot(y_pred[:100], label="Predicted")
    ax.legend()

    st.pyplot(fig)

    # =========================
    # SIMPLE PREDICTION UI
    # =========================
    st.subheader("🔮 Predict Energy Consumption")

    year = st.number_input("Year", int(data['Year'].min()), int(data['Year'].max()), 2007)
    month = st.number_input("Month", 1, 12, 1)
    day = st.number_input("Day", 1, 31, 1)

    if st.button("Predict"):
        input_data = np.array([[year, month, day]])
        prediction = model.predict(input_data)

        st.success(f"Predicted Global Active Power: {prediction[0]:.4f}")

else:
    st.info("⬆️ Please upload the dataset to start analysis")