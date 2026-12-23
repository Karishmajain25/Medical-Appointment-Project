# Medical Appointment No-Show Prediction and Demand Forecasting

## 1. Project Overview

This project uses machine learning to predict whether a patient will miss a medical appointment and forecast daily appointment demand.

The main objective is to help hospitals manage appointments and plan staff requirements.

## 2. Dataset

The dataset contains 109,593 rows and 26 columns.

- 68.22% of appointments were attended.
- 31.78% of appointments were missed.

## 3. Data Dictionary

| Column | Description |
|---|---|
| specialty | Medical department |
| appointment_time | Appointment time |
| gender | Patient gender |
| no_show | Whether the appointment was missed |
| age | Patient age |
| disability | Disability information |
| place | Patient location |
| appointment_shift | Appointment shift |
| under_12_years_old | Age below 12 indicator |
| over_60_years_old | Age above 60 indicator |
| patient_needs_companion | Companion requirement |
| appointment_date_continuous | Appointment date |
| Hipertension | Hypertension status |
| Diabetes | Diabetes status |
| Alcoholism | Alcoholism status |
| Handcap | Handicap indicator |
| Scholarship | Scholarship indicator |
| SMS_received | SMS reminder status |
| average_temp_day | Average temperature |
| average_rain_day | Average rainfall |
| max_temp_day | Maximum temperature |
| max_rain_day | Maximum rainfall |
| rainy_day_before | Previous day rain indicator |
| storm_day_before | Previous day storm indicator |
| rain_intensity | Rain intensity |
| heat_intensity | Heat intensity |

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## 5. Project Steps

- Data loading and analysis
- Missing value handling
- Feature engineering
- Data preprocessing
- Model training and evaluation
- Demand forecasting
- Streamlit application development

## 6. Machine Learning Models

### Classification Models

- Logistic Regression
- Random Forest
- Gradient Boosting

### Forecasting Models

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## 7. Model Results

Gradient Boosting was selected for no-show prediction.

- Accuracy: 69.69%
- F1 Score (No-Show Class): 0.64
- ROC-AUC: 0.78

Random Forest was selected for demand forecasting.

- MAE: 141.84
- RMSE: 239.75
- MAPE: 2745.61%
- R² Score: 0.29

The ROC-AUC target was achieved. However, the F1 score and forecasting performance targets were not achieved. Further model improvement is required.

## 8. Installation and Setup

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn streamlit joblib matplotlib ipykernel
```

Keep the dataset and saved model files in the project folder.

## 9. How to Run

Open the project folder in VS Code.

Open the terminal and run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 10. Application Screenshots

### No-Show Prediction

![No-Show Prediction](no_show_result.png)

### Overall Demand Forecasting

![Overall Demand Forecasting](overall_demand.png)

### Specialty-wise Demand Forecasting

![Specialty Demand Forecasting](specialty_demand.png)

## 11. Business Benefits

- Identify patients with a higher risk of missing appointments.
- Support appointment reminder planning.
- Understand appointment demand.
- Support hospital staff scheduling.

## 12. Conclusion

This project demonstrates the use of machine learning for medical appointment prediction and demand forecasting. The Streamlit application provides an interactive interface for both tasks.

The models are experimental and require further improvement and validation before real-world healthcare use.
## 13. Business Insights

- Location, age and temperature are important prediction factors.
- Psychotherapy has the highest recorded specialty demand.
- Demand varies across months and locations.

## 14. Limitations

- Some model performance targets were not achieved.
- Weather counts do not prove causation.
- Further model validation is required.