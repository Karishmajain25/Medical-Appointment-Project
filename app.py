
import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_models():
    no_show_model = joblib.load("no_show_model.joblib")

    demand_model = joblib.load("demand_forecast_model.joblib")

    specialty_models = joblib.load("specialty_models.joblib")

    return no_show_model, demand_model, specialty_models
st.set_page_config(
    page_title="Medical Appointment Prediction",
    page_icon="🏥",
    layout="wide"
)
no_show_model, demand_model, specialty_models = load_models()

df = pd.read_csv("Medical_appointment_data.csv")
st.title("🏥 Medical Appointment Prediction")

st.write(
    "No-Show Prediction and Demand Forecasting System"
)

tab1, tab2 = st.tabs([
    "No-Show Prediction",
    "Demand Forecasting"
])


with tab1:
    st.header("Patient No-Show Prediction")

    st.write("Enter patient and appointment details")

    with st.form("patient_form"):

        patient = {}

        col1, col2, col3 = st.columns(3)

        features = no_show_model.feature_names_in_

        date = st.date_input("Appointment Date")

        for i, feature in enumerate(features):

            if feature in [
                "month", "day_of_week", "is_weekend",
                "under_12_years_old", "over_60_years_old"
            ]:
                continue

            with [col1, col2, col3][i % 3]:

                if feature in df.columns:

                    if pd.api.types.is_numeric_dtype(df[feature]):

                        patient[feature] = st.number_input(
                            feature,
                            min_value=float(df[feature].min()),
                            max_value=float(df[feature].max()),
                            value=float(df[feature].median())
                        )

                    else:

                        options = sorted(
                            df[feature].dropna().unique().tolist()
                        )

                        patient[feature] = st.selectbox(
                            feature, options
                        )

        patient["month"] = date.month
        patient["day_of_week"] = date.weekday()
        patient["is_weekend"] = int(date.weekday() >= 5)

        patient["under_12_years_old"] = int(
            patient["age"] < 12
        )

        patient["over_60_years_old"] = int(
            patient["age"] > 60
        )

        submitted = st.form_submit_button(
            "Predict No-Show Risk"
        )

    if submitted:

        try:
            with st.spinner("Predicting..."):

                input_data = pd.DataFrame([patient])
                input_data = input_data[list(features)]

                probability = no_show_model.predict_proba(
                    input_data
                )[0][1]

                st.metric(
                    "Estimated No-Show Risk Score",
                    f"{probability * 100:.2f}%"
                )

                if probability >= 0.5:
                    st.warning("High No-Show Risk")
                else:
                    st.success("Low No-Show Risk")

                st.caption(
                    "Experimental model. Not validated for clinical use."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")



with tab2:
    st.header("Appointment Demand Forecasting")

    specialty = st.selectbox(
        "Select Specialty",
        ["Overall Demand"] + sorted(
            specialty_models.keys()
        )
    )

    days = st.slider(
        "Number of days to forecast",
        min_value=1,
        max_value=30,
        value=7
    )

    if st.button("Forecast Demand"):

        try:
            with st.spinner("Forecasting demand..."):

                data = df.copy()

                data["appointment_date_continuous"] = pd.to_datetime(
                    data["appointment_date_continuous"]
                )

                all_dates = pd.date_range(
                    data["appointment_date_continuous"].min(),
                    data["appointment_date_continuous"].max()
                )

                if specialty == "Overall Demand":
                    model = demand_model
                else:
                    model = specialty_models[specialty]

                    data = data[
                        data["specialty"] == specialty
                    ]

                history = data.groupby(
                    "appointment_date_continuous"
                ).size().reindex(
                    all_dates, fill_value=0
                )

                values = history.tolist()

                last_date = history.index.max()

                forecasts = []

                for i in range(1, days + 1):

                    future_date = last_date + pd.Timedelta(days=i)

                    features = pd.DataFrame([{
                        "day_of_week": future_date.weekday(),
                        "month": future_date.month,
                        "day": future_date.day,
                        "is_weekend": int(future_date.weekday() >= 5),
                        "lag_1": values[-1],
                        "lag_7": values[-7],
                        "rolling_mean_7": np.mean(values[-7:])
                    }])

                    features = features[
                        list(model.feature_names_in_)
                    ]

                    prediction = max(
                        0, round(float(model.predict(features)[0]))
                    )

                    values.append(prediction)

                    forecasts.append({
                        "Date": future_date,
                        "Predicted Appointments": prediction
                    })

                forecast_df = pd.DataFrame(forecasts)

                st.metric(
                    "Total Predicted Appointments",
                    int(forecast_df["Predicted Appointments"].sum())
                )

                st.dataframe(forecast_df)

                st.line_chart(
                    forecast_df.set_index("Date")
                )

                st.caption(
                    "Experimental forecast from the last available dataset date. "
                    "Multi-day accuracy has not been validated."
                )

        except Exception as e:
            st.error(f"Forecasting error: {e}")
