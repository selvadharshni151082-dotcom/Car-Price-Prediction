import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ---------------- TITLE ----------------

st.title("🚗 Car Price Prediction")

# ---------------- LOAD DATA ----------------

try:
    df = pd.read_csv("car.csv")

except FileNotFoundError:

    st.error(
        "car.csv was not found.\n\n"
        "Place car.csv inside the CPP folder."
    )

    st.stop()

# ---------------- CLEAN DATA ----------------

if "name" in df.columns:
    df.drop("name", axis=1, inplace=True)

df["selling_price"] = pd.to_numeric(
    df["selling_price"],
    errors="coerce"
)

df["km_driven"] = pd.to_numeric(
    df["km_driven"],
    errors="coerce"
)

df.dropna(inplace=True)

# ---------------- CAR AGE ----------------

if "year" in df.columns:

    df["car_age"] = 2026 - df["year"]

    df.drop(
        "year",
        axis=1,
        inplace=True
    )

# ---------------- ENCODING ----------------

df = pd.get_dummies(
    df,
    drop_first=True
)

# ---------------- FEATURES ----------------

X = df.drop(
    "selling_price",
    axis=1
)

y = df["selling_price"]

model_columns = X.columns

# ---------------- TRAIN MODEL ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# ---------------- INPUTS ----------------

st.subheader("Enter Car Details")

car_age = st.number_input(
    "Car Age",
    min_value=0.0,
    max_value=50.0,
    step=1.0
)

km_driven = st.number_input(
    "Km Driven",
    min_value=0.0,
    step=100.0
)

fuel = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
)

transmission = st.selectbox(
    "Transmission",
    ["Manual", "Automatic"]
)

owner = st.number_input(
    "Owners",
    min_value=0,
    max_value=5
)

# ---------------- CHARTS ----------------

st.subheader("📊 Price Distribution")

fig, ax = plt.subplots()

sns.histplot(
    df["selling_price"],
    bins=20,
    kde=True,
    ax=ax
)

st.pyplot(fig)

st.subheader("📈 Car Age vs Price")

fig2, ax2 = plt.subplots()

sns.scatterplot(
    data=df,
    x="car_age",
    y="selling_price",
    ax=ax2
)

st.pyplot(fig2)

st.subheader("🔥 Correlation Heatmap")

fig3, ax3 = plt.subplots(
    figsize=(10, 6)
)

corr = df.corr()

sns.heatmap(
    corr,
    cmap="coolwarm",
    ax=ax3
)

st.pyplot(fig3)

# ---------------- PREDICTION ----------------

if st.button("Predict Price"):

    input_dict = {

        "car_age": car_age,

        "km_driven": km_driven,

        "owner": owner
    }

    for f in [
        "CNG",
        "Diesel",
        "Electric",
        "LPG",
        "Petrol"
    ]:

        input_dict[f"fuel_{f}"] = (
            1 if fuel == f else 0
        )

    input_dict["transmission_Manual"] = (
        1 if transmission == "Manual"
        else 0
    )

    input_df = pd.DataFrame(
        [input_dict]
    )

    for col in model_columns:

        if col not in input_df.columns:

            input_df[col] = 0

    input_df = input_df[model_columns]

    predicted_price = model.predict(
        input_df
    )[0]

    st.success(
        f"Predicted Price: ₹{predicted_price:,.2f}"
    )