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
    # Baseline: Predict next diagnosis using current diagnosis

    baseline_predictions = (
        pd.to_numeric(
            test_df["CURRENT_DIAGNOSIS"],
            errors="coerce"
        )
        .map({
            1: "CN",
            2: "MCI",
            3: "AD"
        })
    )

    if baseline_predictions.isna().any():
        raise ValueError(
            "Invalid values found in baseline predictions!"
        )

    baseline_predictions = baseline_predictions.to_numpy()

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

    baseline_metrics = evaluate_model(
        y_test,
        baseline_predictions
    )

    comparison_df = pd.DataFrame(
        [
            {
                "MODEL": "Persistence Baseline",
                **baseline_metrics
            },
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
    # Persistence Baseline Evaluation

    print("\nPersistence Baseline Confusion Matrix")

    baseline_cm = confusion_matrix(
        y_test,
        baseline_predictions,
        labels=labels
    )

    print(baseline_cm)

    print("\nPersistence Baseline Classification Report")

    print(
        classification_report(
            y_test,
            baseline_predictions,
            labels=labels,
            zero_division=0
        )
    )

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
        "BASELINE_PREDICTION": baseline_predictions,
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
    # --------------------------------------------------
    # 12. Participant-Level Bootstrap Comparison
    # --------------------------------------------------

    print("\nParticipant-Level Bootstrap Comparison")

    rng = np.random.default_rng(42)

    participant_ids = predictions_df["RID"].unique()

    rid_values = predictions_df["RID"].to_numpy()
    actual = predictions_df["ACTUAL_LABEL"].to_numpy()
    baseline = predictions_df["BASELINE_PREDICTION"].to_numpy()
    centralized = predictions_df["CENTRALIZED_PREDICTION"].to_numpy()

    participant_rows = {
        rid: np.flatnonzero(rid_values == rid)
        for rid in participant_ids
    }

    bootstrap_accuracy = []
    bootstrap_f1 = []

    labels = ["AD", "CN", "MCI"]

    for _ in range(2000):
        sampled_ids = rng.choice(
            participant_ids,
            size=len(participant_ids),
            replace=True
        )

        sampled_indices = np.concatenate([
            participant_rows[rid]
            for rid in sampled_ids
        ])

        y_boot = actual[sampled_indices]
        baseline_boot = baseline[sampled_indices]
        centralized_boot = centralized[sampled_indices]

        accuracy_difference = (
                accuracy_score(y_boot, centralized_boot)
                - accuracy_score(y_boot, baseline_boot)
        )

        f1_difference = (
                f1_score(
                    y_boot,
                    centralized_boot,
                    average="macro",
                    labels=labels,
                    zero_division=0
                )
                -
                f1_score(
                    y_boot,
                    baseline_boot,
                    average="macro",
                    labels=labels,
                    zero_division=0
                )
        )

        bootstrap_accuracy.append(accuracy_difference)
        bootstrap_f1.append(f1_difference)

    # Calculate 95% Confidence Intervals

    accuracy_ci = np.percentile(
        bootstrap_accuracy,
        [2.5, 97.5]
    )

    f1_ci = np.percentile(
        bootstrap_f1,
        [2.5, 97.5]
    )

    observed_accuracy_difference = (
            accuracy_score(actual, centralized)
            - accuracy_score(actual, baseline)
    )

    observed_f1_difference = (
            f1_score(
                actual,
                centralized,
                average="macro",
                labels=labels,
                zero_division=0
            )
            -
            f1_score(
                actual,
                baseline,
                average="macro",
                labels=labels,
                zero_division=0
            )
    )

    print(
        "Accuracy Difference (Centralized - Baseline):",
        observed_accuracy_difference
    )

    print("Accuracy 95% CI:", accuracy_ci)

    print(
        "Macro F1 Difference (Centralized - Baseline):",
        observed_f1_difference
    )

    print("Macro F1 95% CI:", f1_ci)

    print("\nBootstrap Analysis Completed.")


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