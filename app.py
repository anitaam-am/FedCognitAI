from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import streamlit as st

import altair as alt


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="FedCognitAI",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# 2. Project Paths
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent

models_folder = project_folder / "models"

processed_folder = (
    project_folder / "data" / "processed"
)


# --------------------------------------------------
# 3. Load Trained Models
# --------------------------------------------------

@st.cache_resource
def load_models():

    centralized_model = joblib.load(
        models_folder / "centralized_model.joblib"
    )

    federated_artifact = joblib.load(
        models_folder / "federated_model.joblib"
    )

    federated_model = federated_artifact["model"]

    federated_preprocessor = (
        federated_artifact["preprocessor"]
    )

    return (
        centralized_model,
        federated_model,
        federated_preprocessor
    )


# --------------------------------------------------
# 4. Helper Functions
# --------------------------------------------------

def diagnosis_label(value):

    mapping = {
        1: "CN",
        2: "MCI",
        3: "AD"
    }

    try:
        numeric_value = int(float(value))

        if numeric_value in mapping:
            return f"{mapping[numeric_value]} ({numeric_value})"

    except (ValueError, TypeError):
        pass

    return str(value)


def gender_label(value):

    if isinstance(value, (int, float, np.number)):
        return f"Code {value:g}"

    return str(value)


# --------------------------------------------------
# 5. Main Application
# --------------------------------------------------

st.title("FedCognitAI")

st.subheader(
    "Federated Learning for Cognitive Diagnosis Prediction"
)

st.caption(
    "Centralized Machine Learning vs Federated Learning"
)

st.info(
    "This application is an educational research prototype. "
    "Its predictions are not intended for clinical diagnosis."
)


# --------------------------------------------------
# 6. Load Models
# --------------------------------------------------

try:

    (
        centralized_model,
        federated_model,
        federated_preprocessor
    ) = load_models()

except Exception as error:

    st.error(f"Could not load models: {error}")
    st.stop()


# --------------------------------------------------
# 7. Extract Available Categories
# --------------------------------------------------

centralized_preprocessor = (
    centralized_model.named_steps["preprocessor"]
)

categorical_pipeline = (
    centralized_preprocessor.named_transformers_[
        "categorical"
    ]
)

encoder = categorical_pipeline.named_steps["encoder"]

gender_options = list(encoder.categories_[0])

diagnosis_options = list(encoder.categories_[1])


# --------------------------------------------------
# 8. Application Tabs
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "Model Comparison",
    "About Project"
])


# ==================================================
# TAB 1: PREDICTION
# ==================================================

with tab1:

    st.header("Next Visit Diagnosis Prediction")

    st.write(
        "Enter patient features to predict the next "
        "visit diagnosis label."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=110,
                value=70
            )

            gender = st.selectbox(
                "Gender Category",
                options=gender_options,
                format_func=gender_label
            )

            education_missing = st.checkbox(
                "Education information unavailable"
            )

            education = st.number_input(
                "Years of Education",
                min_value=0,
                max_value=30,
                value=16,
                disabled=education_missing
            )

        with col2:

            current_diagnosis = st.selectbox(
                "Current Diagnosis",
                options=diagnosis_options,
                format_func=diagnosis_label
            )

            mmse_missing = st.checkbox(
                "MMSE information unavailable"
            )

            mmse = st.number_input(
                "MMSE Score",
                min_value=0,
                max_value=30,
                value=25,
                disabled=mmse_missing
            )

        submitted = st.form_submit_button(
            "Predict Next Diagnosis",
            width="stretch"
        )

    if submitted:

        input_data = pd.DataFrame([{

            "AGE": age,

            "PTEDUCAT_FEATURE": (
                np.nan if education_missing
                else education
            ),

            "MMSCORE_FEATURE": (
                np.nan if mmse_missing
                else mmse
            ),

            "PTGENDER_FEATURE": gender,

            "CURRENT_DIAGNOSIS": current_diagnosis

        }])

        # Centralized Prediction

        centralized_prediction = (
            centralized_model.predict(input_data)[0]
        )

        centralized_probabilities = (
            centralized_model.predict_proba(input_data)[0]
        )

        # Federated Prediction

        federated_input = (
            federated_preprocessor.transform(input_data)
        )

        federated_prediction = (
            federated_model.predict(federated_input)[0]
        )

        federated_probabilities = (
            federated_model.predict_proba(federated_input)[0]
        )

        st.divider()

        st.subheader("Prediction Results")

        result1, result2 = st.columns(2)

        with result1:

            st.markdown("### Centralized Model")

            st.success(
                f"Predicted Label: {centralized_prediction}"
            )

        with result2:

            st.markdown("### Federated Model")

            st.success(
                f"Predicted Label: {federated_prediction}"
            )

        # Probability Comparison

        st.divider()

        st.subheader("Class Probabilities")

        probability_col1, probability_col2 = st.columns(2)

        centralized_probability_df = pd.DataFrame({

            "Class": [
                str(c)
                for c in centralized_model.classes_
            ],

            "Probability": centralized_probabilities

        })

        federated_probability_df = pd.DataFrame({

            "Class": [
                str(c)
                for c in federated_model.classes_
            ],

            "Probability": federated_probabilities

        })

        with probability_col1:

            st.markdown("**Centralized Model**")

            st.dataframe(
                centralized_probability_df,
                width="stretch",
                hide_index=True
            )

            st.bar_chart(
                centralized_probability_df.set_index("Class")
            )

        with probability_col2:

            st.markdown("**Federated Model**")

            st.dataframe(
                federated_probability_df,
                width="stretch",
                hide_index=True
            )

            st.bar_chart(
                federated_probability_df.set_index("Class")
            )

        if centralized_prediction == federated_prediction:

            st.success(
                "Both models predicted the same class."
            )

        else:

            st.warning(
                "The two models produced different predictions."
            )

        st.caption(
            "Probabilities are model estimates, not clinical certainty."
        )


# ==================================================
# ==================================================
# TAB 2: MODEL COMPARISON
# ==================================================

with tab2:

    st.header("Centralized vs Federated Performance")

    comparison_path = (
        processed_folder / "model_comparison.csv"
    )

    if comparison_path.exists():

        comparison_df = pd.read_csv(
            comparison_path
        )

        st.subheader("Performance Summary")

        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True
        )

        st.divider()

        st.subheader("Performance Metrics Comparison")

        chart_columns = [
            "Accuracy",
            "Precision_Macro",
            "Recall_Macro",
            "Macro_F1"
        ]

        chart_data = comparison_df.melt(
            id_vars="MODEL",
            value_vars=chart_columns,
            var_name="Metric",
            value_name="Value"
        )

        chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X(
                "MODEL:N",
                title="Model"
            ),
            y=alt.Y(
                "Value:Q",
                title="Score",
                scale=alt.Scale(domain=[0, 1])
            ),
            xOffset=alt.XOffset("Metric:N"),
            color=alt.Color(
                "Metric:N",
                title="Evaluation Metrics"
            ),
            tooltip=[
                "MODEL",
                "Metric",
                alt.Tooltip("Value:Q", format=".4f")
            ]
        ).properties(
            title="Centralized vs Federated Performance",
            height=450
        )

        st.altair_chart(
            chart,
            width="stretch"
        )

        st.caption(
            "All metrics range from 0 to 1. "
            "Higher values indicate better performance."
        )

        st.divider()

        st.subheader("Model Agreement")

        predictions_path = (
                processed_folder / "model_predictions.csv"
        )

        if predictions_path.exists():

            predictions_df = pd.read_csv(
                predictions_path
            )

            agreement = predictions_df[
                "PREDICTIONS_MATCH"
            ].astype(str).str.lower().eq("true").mean()

            if agreement == 1:

                st.success(
                    "Both models achieved identical predictions "
                    "on the test dataset."
                )

            else:

                st.warning(
                    f"Prediction Agreement: {agreement:.2%}"
                )

        else:

            st.warning(
                "Prediction results are not available. "
                "Run compare_models.py first."
            )
        # Probability Comparison

        probability_path = (
                processed_folder
                / "probability_comparison.csv"
        )

        if probability_path.exists():
            probability_df = pd.read_csv(
                probability_path
            )

            metrics = probability_df.iloc[0]

            st.divider()

            st.subheader(
                "Prediction Probability Comparison"
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Mean Difference",
                    f"{metrics['MEAN_ABSOLUTE_DIFFERENCE'] * 100:.3f} pp"
                )

            with col2:
                st.metric(
                    "Maximum Difference",
                    f"{metrics['MAXIMUM_ABSOLUTE_DIFFERENCE'] * 100:.3f} pp"
                )

            with col3:
                raw_identical = metrics["PROBABILITIES_IDENTICAL"]

                identical = (
                    raw_identical
                    if isinstance(raw_identical, (bool, np.bool_))
                    else str(raw_identical).strip().lower()
                         in {"true", "1", "yes"}
                )

                st.metric(
                    "Identical Probabilities",
                    "Yes" if identical else "No"
                )

    else:

        st.warning(
            "Model comparison file was not found."
        )
# ==================================================
# TAB 3: ABOUT PROJECT
# ==================================================

with tab3:

    st.header("About FedCognitAI")

    st.write(
        """
        FedCognitAI is an educational machine learning
        project focused on predicting future cognitive
        diagnosis labels using longitudinal data.
        """
    )

    st.subheader("Project Architecture")

    st.write("""
    - Dataset: ADNI
    - Machine Learning: Scikit-learn
    - Centralized Model: SGDClassifier
    - Federated Algorithm: FedAvg
    - Number of Clients: 3
    - Communication Rounds: 20
    - Evaluation: Accuracy, Precision, Recall and F1-score
    - Interface: Streamlit
    """)

    st.subheader("Diagnosis Classes")

    st.write("""
    - CN: Cognitively Normal
    - MCI: Mild Cognitive Impairment
    - AD: Alzheimer's Disease
    """)
    st.subheader("Implementation Notes and Limitations")

    st.write("""
        - Three clients are simulated by dividing
          participants from the ADNI dataset.

        - FedAvg is used to aggregate local model parameters.

        - Data preprocessing is currently performed centrally.

        - This project demonstrates federated learning
          in a simulated environment, not a deployment
          across independent hospitals.

        - The application is intended for academic
          research and educational purposes.
        """)

    st.info(
        "This application is intended for academic "
        "demonstration and research purposes only."
    )


# --------------------------------------------------
# 9. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "FedCognitAI | Academic Artificial Intelligence Project"
)