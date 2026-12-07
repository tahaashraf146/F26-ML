
import os
import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Zero Day Attack Detection System",
    page_icon="🔐",
    layout="wide"
)

# =====================================================
# CUSTOM STYLE
# =====================================================

st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: bold;
    text-align: center;
}
.sub-title {
    text-align: center;
    color: gray;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🔐 ZERO DAY ATTACK DETECTION SYSTEM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Machine Learning Based Ransomware Classification</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Dataset Prediction",
        "Model Evaluation",
        "About Project"
    ]
)

# =====================================================
# CONSTANTS
# =====================================================

FEATURES = [
    "Time",
    "Protcol",
    "Flag",
    "Family",
    "Clusters",
    "SeddAddress",
    "ExpAddress",
    "BTC",
    "USD",
    "Netflow_Bytes",
    "IPaddress",
    "Threats",
    "Port"
]

RF_PATH = "random_forest_model.pkl"
SVM_PATH = "svm_model.pkl"

# =====================================================
# SESSION STATE
# =====================================================

if "results" not in st.session_state:
    st.session_state.results = None

if "actual_labels" not in st.session_state:
    st.session_state.actual_labels = None

# =====================================================
# MODEL LOADER
# =====================================================

@st.cache_resource
def load_models():

    if not os.path.exists(RF_PATH):
        raise FileNotFoundError(RF_PATH)

    if not os.path.exists(SVM_PATH):
        raise FileNotFoundError(SVM_PATH)

    rf = joblib.load(RF_PATH)
    svm = joblib.load(SVM_PATH)

    return rf, svm

# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    st.header("📊 Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "50,000")
    col2.metric("Input Features", "13")
    col3.metric("ML Algorithms", "2")

    st.markdown("---")

    st.subheader("Machine Learning Models")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🌳 Random Forest Classifier")
        st.write(
            "An ensemble learning algorithm "
            "used for ransomware classification."
        )

    with col2:
        st.info("📈 Support Vector Machine")
        st.write(
            "A supervised machine learning algorithm "
            "used for classification."
        )

    st.subheader("Model Accuracy Overview")

    # These are previously reported figures, not live evaluation.
    model_names = ["Random Forest", "SVM"]
    accuracies = [95.5, 88.6]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(model_names, accuracies)

    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Previously Reported Model Accuracy")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "These accuracy figures are reference values. "
        "See Model Evaluation for metrics calculated from uploaded labelled data."
    )

# =====================================================
# DATASET PREDICTION
# =====================================================

elif page == "Dataset Prediction":

    st.header("📤 Upload Dataset")

    st.write(
        "Upload a CSV or Excel file containing the 13 required features."
    )

    uploaded_file = st.file_uploader(
        "Choose Dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):
                data = pd.read_csv(uploaded_file)
            else:
                data = pd.read_excel(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.subheader("Dataset Information")

            col1, col2 = st.columns(2)

            col1.metric("Total Rows", len(data))
            col2.metric("Total Columns", len(data.columns))

            actual_labels = None

            if "Prediction" in data.columns:
                actual_labels = data["Prediction"].copy()
                data = data.drop(columns=["Prediction"])

            missing = [
                feature for feature in FEATURES
                if feature not in data.columns
            ]

            if missing:

                st.error("Missing required columns:")
                st.write(missing)

            elif data.empty:

                st.error("Uploaded dataset is empty.")

            else:

                data = data[FEATURES]

                st.subheader("Dataset Preview")

                st.dataframe(
                    data.head(10),
                    use_container_width=True
                )

                st.write("Missing values:", int(data.isna().sum().sum()))

                if st.button(
                    "🚀 Generate Predictions",
                    use_container_width=True
                ):

                    with st.spinner("Loading models and predicting..."):

                        rf_model, svm_model = load_models()

                        rf_predictions = rf_model.predict(data)
                        svm_predictions = svm_model.predict(data)

                        results = data.copy()

                        results["Random Forest Prediction"] = rf_predictions
                        results["SVM Prediction"] = svm_predictions

                        st.session_state.results = results
                        st.session_state.actual_labels = actual_labels

                    st.success("Predictions generated successfully!")

        except Exception as e:

            st.error(f"Prediction error: {e}")

    # Display saved results outside upload block

    if st.session_state.results is not None:

        results = st.session_state.results

        st.markdown("---")
        st.header("📋 Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", len(results))

        agreement = (
            results["Random Forest Prediction"]
            == results["SVM Prediction"]
        ).mean() * 100

        col2.metric("Model Agreement", f"{agreement:.2f}%")

        col3.metric(
            "Different Predictions",
            int(
                (
                    results["Random Forest Prediction"]
                    != results["SVM Prediction"]
                ).sum()
            )
        )

        st.dataframe(
            results,
            use_container_width=True
        )

        # Prediction class distribution

        st.subheader("Prediction Class Distribution")

        distribution = pd.DataFrame({
            "Random Forest": results[
                "Random Forest Prediction"
            ].value_counts(),
            "SVM": results[
                "SVM Prediction"
            ].value_counts()
        }).fillna(0)

        st.bar_chart(distribution)

        # CSV download

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction CSV",
            data=csv,
            file_name="prediction_results.csv",
            mime="text/csv"
        )

# =====================================================
# MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.header("🎯 Model Evaluation")

    results = st.session_state.results
    actual = st.session_state.actual_labels

    if results is None:

        st.warning(
            "First upload a labelled dataset and generate predictions."
        )

    elif actual is None:

        st.warning(
            "Actual Prediction column is missing. "
            "Genuine evaluation metrics cannot be calculated."
        )

    elif actual.isna().any():

        st.warning(
            "Actual labels contain missing values. "
            "Evaluation is unavailable until these are addressed."
        )

    else:

        rf_predictions = results["Random Forest Prediction"]
        svm_predictions = results["SVM Prediction"]

        models = {
            "Random Forest": rf_predictions,
            "SVM": svm_predictions
        }

        labels = sorted(
            set(actual) |
            set(rf_predictions) |
            set(svm_predictions)
        )

        evaluation_rows = []

        for name, predictions in models.items():

            accuracy = accuracy_score(actual, predictions)

            precision = precision_score(
                actual,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                actual,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                actual,
                predictions,
                average="weighted",
                zero_division=0
            )

            evaluation_rows.append({
                "Model": name,
                "Accuracy": round(accuracy * 100, 2),
                "Precision": round(precision * 100, 2),
                "Recall": round(recall * 100, 2),
                "F1 Score": round(f1 * 100, 2)
            })

        evaluation_df = pd.DataFrame(evaluation_rows)

        st.subheader("Performance Metrics")

        st.dataframe(
            evaluation_df,
            use_container_width=True
        )

        st.subheader("Model Performance Comparison")

        chart_df = evaluation_df.set_index("Model")

        st.bar_chart(chart_df)

        # Confusion matrices

        for name, predictions in models.items():

            st.markdown("---")
            st.subheader(f"{name} Confusion Matrix")

            cm = confusion_matrix(
                actual,
                predictions,
                labels=labels
            )

            fig, ax = plt.subplots(figsize=(7, 5))

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=labels
            )

            display.plot(
                ax=ax,
                cmap="Blues",
                values_format="d"
            )

            ax.set_title(name)
            st.pyplot(fig)
            plt.close(fig)

            # Classification report

            st.subheader(f"{name} Classification Report")

            report = classification_report(
                actual,
                predictions,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True
            )

        # Evaluation report download

        report_csv = evaluation_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Evaluation Report",
            data=report_csv,
            file_name="model_evaluation.csv",
            mime="text/csv"
        )

# =====================================================
# ABOUT PROJECT
# =====================================================

elif page == "About Project":

    st.header("📚 About This Project")

    st.write(
        "Zero Day Attack Detection is an educational "
        "machine learning project for ransomware classification."
    )

    st.subheader("Project Details")

    st.write("**Dataset:** UGRansomware")
    st.write("**Total Records:** 50,000")
    st.write("**Features:** 13")
    st.write("**Target:** Prediction")
    st.write("**Classes:** A, S, SS")

    st.subheader("Algorithms")

    st.write("1. Random Forest Classifier")
    st.write("2. Support Vector Machine (SVM)")

    st.subheader("Project Workflow")

    st.write("""
    1. Dataset collection
    2. Data preprocessing
    3. Exploratory data analysis
    4. Model training
    5. Model evaluation
    6. Ransomware classification
    7. Result visualization
    """)

    st.warning(
        "A model tested on a known dataset is not automatically "
        "proven to detect genuinely unseen zero-day attacks. "
        "That requires separate evaluation on unseen ransomware families."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "ZERO DAY ATTACK DETECTION ML PROJECT | "
    "Random Forest + SVM | Educational Research Project"
)
