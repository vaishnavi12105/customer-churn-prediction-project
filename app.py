from pathlib import Path
import logging
import pickle

import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.sav"
DATA_PATH = BASE_DIR / "tel_churn.csv"

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

model = pickle.load(open(MODEL_PATH, "rb"))
MODEL_FEATURES = list(model.feature_names_in_)

FORM_FIELDS = [
    ("query1", "SeniorCitizen"),
    ("query2", "MonthlyCharges"),
    ("query3", "TotalCharges"),
    ("query4", "gender"),
    ("query5", "Partner"),
    ("query6", "Dependents"),
    ("query7", "PhoneService"),
    ("query8", "MultipleLines"),
    ("query9", "InternetService"),
    ("query10", "OnlineSecurity"),
    ("query11", "OnlineBackup"),
    ("query12", "DeviceProtection"),
    ("query13", "TechSupport"),
    ("query14", "StreamingTV"),
    ("query15", "StreamingMovies"),
    ("query16", "Contract"),
    ("query17", "PaperlessBilling"),
    ("query18", "PaymentMethod"),
    ("query19", "tenure"),
]

NUMERIC_FIELDS = ["SeniorCitizen", "MonthlyCharges", "TotalCharges", "tenure"]
CATEGORICAL_CHOICES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

TENURE_LABELS = ["1 - 12", "13 - 24", "25 - 36", "37 - 48", "49 - 60", "61 - 72"]
TENURE_BINS = list(range(1, 80, 12))


def validate_training_file():
    """Log CSV sanity checks without depending on the CSV for live prediction."""
    if not DATA_PATH.exists():
        app.logger.warning("Training CSV was not found at %s", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)
    for column in ["SeniorCitizen", "MonthlyCharges", "TotalCharges"]:
        if column in df.columns:
            converted = pd.to_numeric(df[column], errors="coerce")
            missing = int(converted.isna().sum())
            if missing:
                app.logger.warning("%s has %s NaN values after numeric conversion.", column, missing)

    missing_features = [column for column in MODEL_FEATURES if column not in df.columns]
    if missing_features:
        app.logger.info(
            "CSV does not already contain every model feature. This is OK for prediction. Missing: %s",
            missing_features,
        )


def empty_form_values():
    return {field: "" for _, field in FORM_FIELDS}


def parse_float(raw_value, field_name):
    value = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
    if pd.isna(value):
        raise ValueError(f"{field_name} must be a valid number.")
    value = float(value)
    if value < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    return value


def parse_int(raw_value, field_name):
    value = parse_float(raw_value, field_name)
    if not value.is_integer():
        raise ValueError(f"{field_name} must be a whole number.")
    return int(value)


def read_customer_form(form):
    values = {}

    for query_name, field_name in FORM_FIELDS:
        raw_value = form.get(query_name, "")
        values[field_name] = raw_value.strip() if isinstance(raw_value, str) else raw_value

    app.logger.info("Submitted form values: %s", values)

    values["SeniorCitizen"] = parse_int(values["SeniorCitizen"], "SeniorCitizen")
    if values["SeniorCitizen"] not in [0, 1]:
        raise ValueError("SeniorCitizen must be 0 or 1.")

    values["MonthlyCharges"] = parse_float(values["MonthlyCharges"], "MonthlyCharges")
    values["TotalCharges"] = parse_float(values["TotalCharges"], "TotalCharges")
    values["tenure"] = parse_int(values["tenure"], "tenure")
    if values["tenure"] < 1 or values["tenure"] > 72:
        raise ValueError("tenure must be between 1 and 72 months.")

    for field_name, allowed_values in CATEGORICAL_CHOICES.items():
        if values[field_name] not in allowed_values:
            raise ValueError(
                f"{field_name} must be one of: {', '.join(allowed_values)}."
            )

    return values


def preprocess_customer(values):
    new_df = pd.DataFrame([values])

    new_df["SeniorCitizen"] = pd.to_numeric(new_df["SeniorCitizen"], errors="raise").astype(int)
    new_df["MonthlyCharges"] = pd.to_numeric(new_df["MonthlyCharges"], errors="raise").astype(float)
    new_df["TotalCharges"] = pd.to_numeric(new_df["TotalCharges"], errors="raise").astype(float)
    new_df["tenure"] = pd.to_numeric(new_df["tenure"], errors="raise").astype(int)

    new_df["tenure_group"] = pd.cut(
        new_df["tenure"],
        bins=TENURE_BINS,
        right=False,
        labels=TENURE_LABELS,
    )

    if new_df["tenure_group"].isna().any():
        raise ValueError("tenure did not fall into a valid tenure_group.")

    new_df = new_df.drop(columns=["tenure"])
    new_df_dummies = pd.get_dummies(new_df)
    new_df_dummies = new_df_dummies.reindex(columns=MODEL_FEATURES, fill_value=0)

    for column in ["SeniorCitizen", "MonthlyCharges", "TotalCharges"]:
        new_df_dummies[column] = pd.to_numeric(new_df_dummies[column], errors="raise")

    new_df_dummies = new_df_dummies.astype(float)

    if new_df_dummies.isna().any().any():
        bad_columns = new_df_dummies.columns[new_df_dummies.isna().any()].tolist()
        raise ValueError(f"Preprocessing created NaN values in: {', '.join(bad_columns)}.")

    app.logger.info("Prediction columns: %s", new_df_dummies.columns.tolist())
    app.logger.info("Prediction row: %s", new_df_dummies.iloc[0].to_dict())
    return new_df_dummies


@app.route("/", methods=["GET", "POST"])
def home():
    form_values = empty_form_values()

    if request.method == "POST":
        try:
            customer_values = read_customer_form(request.form)
            form_values.update(customer_values)
            prediction_df = preprocess_customer(customer_values)

            prediction = model.predict(prediction_df)[0]
            probabilities = model.predict_proba(prediction_df)[0]
            class_index = list(model.classes_).index(prediction)
            confidence = probabilities[class_index] * 100

            if prediction == 1:
                output1 = "This customer is likely to churn."
            else:
                output1 = "This customer is likely to continue."

            output2 = f"Confidence: {confidence:.2f}%"
            return render_template(
                "home.html",
                values=form_values,
                output1=output1,
                output2=output2,
            )
        except Exception as exc:
            app.logger.exception("Prediction failed")
            for query_name, field_name in FORM_FIELDS:
                form_values[field_name] = request.form.get(query_name, "").strip()
            return render_template(
                "home.html",
                values=form_values,
                error=str(exc),
            )

    return render_template("home.html", values=form_values)


validate_training_file()


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
