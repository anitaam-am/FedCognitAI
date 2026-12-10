from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


print("=" * 60)
print("FedCognitAI - Centralized vs Federated Comparison")
print("=" * 60)


def main():

    # --------------------------------------------------
    # 1. Set Project Paths
    # --------------------------------------------------

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    models_folder = project_folder / "models"

    test_path = (
        processed_folder / "test_dataset.csv"
    )

    centralized_path = (
        models_folder / "centralized_model.joblib"
    )

    federated_path = (
        models_folder / "federated_model.joblib"
    )

    comparison_path = (
        processed_folder / "model_comparison.csv"
    )

    predictions_path = (
        processed_folder / "model_predictions.csv"
    )
    probability_comparison_path = (
            processed_folder / "probability_comparison.csv"
    )

    # --------------------------------------------------
    # 2. Load Models and Test Data
    # --------------------------------------------------

    print("\n1. Loading Models and Test Dataset")

    test_df = pd.read_csv(test_path)

    centralized_model = joblib.load(
        centralized_path
    )

    federated_artifact = joblib.load(
        federated_path
    )

    federated_preprocessor = (
        federated_artifact["preprocessor"]
    )

    federated_model = (
        federated_artifact["model"]
    )

    print("Test dataset:", test_df.shape)

    # --------------------------------------------------
    # 3. Define Features and Target
    # --------------------------------------------------

    print("\n2. Selecting Features and Target")

    feature_columns = [
        "AGE",
        "PTEDUCAT_FEATURE",
        "MMSCORE_FEATURE",
        "PTGENDER_FEATURE",
        "CURRENT_DIAGNOSIS"
    ]

    target_column = "TARGET_NEXT_LABEL"

    X_test = test_df[feature_columns].copy()

    y_test = test_df[target_column]

    # --------------------------------------------------
    # 4. Generate Centralized Predictions
    # --------------------------------------------------

    print("\n3. Generating Centralized Predictions")

    centralized_predictions = (
        centralized_model.predict(X_test)
    )

    print("Centralized predictions completed.")

    # --------------------------------------------------
    # 5. Generate Federated Predictions
    # --------------------------------------------------

    print("\n4. Generating Federated Predictions")

    X_test_processed = (
        federated_preprocessor.transform(X_test)
    )

    federated_predictions = (
        federated_model.predict(X_test_processed)
    )

    print("Federated predictions completed.")
    # --------------------------------------------------
    # Compare Prediction Probabilities
    # --------------------------------------------------

    print("\nProbability Comparison")

    centralized_classes = centralized_model.classes_
    federated_classes = federated_model.classes_

    if not np.array_equal(
            centralized_classes,
            federated_classes
    ):
        raise ValueError("Class order mismatch!")

    centralized_probabilities = (
        centralized_model.predict_proba(X_test)
    )

    federated_probabilities = (
        federated_model.predict_proba(X_test_processed)
    )

    probability_difference = np.abs(
        centralized_probabilities
        - federated_probabilities
    )

    print(
        "Mean Absolute Probability Difference:",
        probability_difference.mean()
    )

    print(
        "Maximum Probability Difference:",
        probability_difference.max()
    )

    print(
        "Probabilities are identical:",
        np.allclose(
            centralized_probabilities,
            federated_probabilities
        )
    )
    probability_metrics_df = pd.DataFrame([{
        "MEAN_ABSOLUTE_DIFFERENCE":
            probability_difference.mean(),

        "MAXIMUM_ABSOLUTE_DIFFERENCE":
            probability_difference.max(),

        "PROBABILITIES_IDENTICAL":
            np.allclose(
                centralized_probabilities,
                federated_probabilities
            )
    }])

    probability_metrics_df.to_csv(
        probability_comparison_path,
        index=False
    )

    print(
        "Probability comparison saved:",
        probability_comparison_path
    )
    # --------------------------------------------------
    # Compare Actual Model Parameters
    # --------------------------------------------------

    print("\nModel Parameter Comparison")

    centralized_classifier = (
        centralized_model.named_steps["classifier"]
    )

    print(
        "Centralized coefficients shape:",
        centralized_classifier.coef_.shape
    )

    print(
        "Federated coefficients shape:",
        federated_model.coef_.shape
    )

    print(
        "Maximum coefficient difference:",
        np.max(
            np.abs(
                centralized_classifier.coef_
                - federated_model.coef_
            )
        )
    )

    print(
        "Maximum intercept difference:",
        np.max(
            np.abs(
                centralized_classifier.intercept_
                - federated_model.intercept_
            )
        )
    )

    print(
        "Coefficients are identical:",
        np.allclose(
            centralized_classifier.coef_,
            federated_model.coef_
        )
    )

    # --------------------------------------------------
    # 6. Define Evaluation Function
    # --------------------------------------------------

    def evaluate_model(y_true, predictions):

        return {
            "Accuracy": accuracy_score(
                y_true,
                predictions
            ),

            "Precision_Macro": precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            ),

            "Recall_Macro": recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0
            ),

            "Macro_F1": f1_score(
                y_true,
                predictions,
                average="macro"
            )
        }

    # --------------------------------------------------
    # 7. Compare Performance
    # --------------------------------------------------

    print("\n5. Comparing Model Performance")

    centralized_metrics = evaluate_model(
        y_test,
        centralized_predictions
    )

    federated_metrics = evaluate_model(
        y_test,
        federated_predictions
    )

    comparison_df = pd.DataFrame(
        [
            {
                "MODEL": "Centralized",
                **centralized_metrics
            },
            {
                "MODEL": "Federated",
                **federated_metrics
            }
        ]
    )

    print("\nPerformance Comparison:")

    print(
        comparison_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------
    # 8. Calculate Prediction Agreement
    # --------------------------------------------------

    print("\n6. Checking Prediction Agreement")

    agreement = np.mean(
        centralized_predictions
        == federated_predictions
    )

    different_predictions = np.sum(
        centralized_predictions
        != federated_predictions
    )

    print(
        "Prediction Agreement:",
        agreement
    )

    print(
        "Different Predictions:",
        different_predictions
    )

    # --------------------------------------------------
    # 9. Compare Confusion Matrices
    # --------------------------------------------------

    print("\n7. Comparing Confusion Matrices")

    labels = ["AD", "CN", "MCI"]

    centralized_cm = confusion_matrix(
        y_test,
        centralized_predictions,
        labels=labels
    )

    federated_cm = confusion_matrix(
        y_test,
        federated_predictions,
        labels=labels
    )

    print("\nCentralized Confusion Matrix:")

    print(centralized_cm)

    print("\nFederated Confusion Matrix:")

    print(federated_cm)

    # --------------------------------------------------
    # 10. Classification Reports
    # --------------------------------------------------

    print("\n8. Centralized Classification Report")

    print(
        classification_report(
            y_test,
            centralized_predictions,
            labels=labels,
            zero_division=0
        )
    )

    print("\n9. Federated Classification Report")

    print(
        classification_report(
            y_test,
            federated_predictions,
            labels=labels,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # 11. Save Comparison Results
    # --------------------------------------------------

    print("\n10. Saving Comparison Results")

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    predictions_df = pd.DataFrame({
        "RID": test_df["RID"],
        "ACTUAL_LABEL": y_test,
        "CENTRALIZED_PREDICTION": centralized_predictions,
        "FEDERATED_PREDICTION": federated_predictions,
        "PREDICTIONS_MATCH": (
            centralized_predictions
            == federated_predictions
        )
    })

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(
        "Comparison saved:",
        comparison_path
    )

    print(
        "Predictions saved:",
        predictions_path
    )

    print("\nModel Comparison Completed!")

    print("=" * 60)


if __name__ == "__main__":
    main()