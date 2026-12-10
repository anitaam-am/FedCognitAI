from pathlib import Path
import pandas as pd
import numpy as np
import joblib


print("=" * 60)
print("FedCognitAI - Project Validation")
print("=" * 60)


def main():

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    models_folder = project_folder / "models"

    failures = []
    total_checks = 0

    def check(name, condition):

        nonlocal total_checks
        total_checks += 1

        if condition:
            print("[PASS]", name)
        else:
            print("[FAIL]", name)
            failures.append(name)
    # 1. Load datasets

    print("\n1. Loading Datasets")

    train_df = pd.read_csv(
        processed_folder / "train_dataset.csv"
    )

    test_df = pd.read_csv(
        processed_folder / "test_dataset.csv"
    )

    assignment_df = pd.read_csv(
        processed_folder / "client_assignments.csv"
    )

    print("Training:", train_df.shape)
    print("Testing:", test_df.shape)

    # 2. Check participant separation

    print("\n2. Checking Participant Separation")

    train_ids = set(train_df["RID"].unique())
    test_ids = set(test_df["RID"].unique())

    check(
        "No participant overlap between train and test",
        len(train_ids & test_ids) == 0
    )

    # 3. Check client assignments

    print("\n3. Checking Client Assignments")

    assignment_ids = set(
        assignment_df["RID"].unique()
    )

    check(
        "Every training participant is assigned",
        assignment_ids == train_ids
    )

    check(
        "No participant assigned to multiple clients",
        assignment_df["RID"].is_unique
    )

    check(
        "Exactly three clients exist",
        assignment_df["CLIENT_ID"].nunique() == 3
    )

    # 4. Check target labels

    print("\n4. Checking Target Labels")

    expected_classes = {"AD", "CN", "MCI"}

    actual_classes = set(
        train_df["TARGET_NEXT_LABEL"].dropna().unique()
    )

    check(
        "All expected classes are present",
        actual_classes == expected_classes
    )

    check(
        "No missing target values",
        train_df["TARGET_NEXT_LABEL"].notna().all()
        and test_df["TARGET_NEXT_LABEL"].notna().all()
    )

    # 5. Load trained models

    print("\n5. Loading Trained Models")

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

    check(
        "Both models loaded successfully",
        centralized_model is not None
        and federated_model is not None
    )

    # 6. Generate test predictions

    print("\n6. Testing Model Predictions")

    feature_columns = [
        "AGE",
        "PTEDUCAT_FEATURE",
        "MMSCORE_FEATURE",
        "PTGENDER_FEATURE",
        "CURRENT_DIAGNOSIS"
    ]

    X_test = test_df[feature_columns].copy()

    y_test = test_df["TARGET_NEXT_LABEL"]

    centralized_predictions = (
        centralized_model.predict(X_test)
    )

    X_test_processed = (
        federated_preprocessor.transform(X_test)
    )

    federated_predictions = (
        federated_model.predict(X_test_processed)
    )

    check(
        "Centralized prediction count is correct",
        len(centralized_predictions) == len(y_test)
    )

    check(
        "Federated prediction count is correct",
        len(federated_predictions) == len(y_test)
    )
    check(
        "Centralized predictions contain only valid classes",
        set(centralized_predictions).issubset(expected_classes)
    )

    # 7. Check prediction agreement

    print("\n7. Comparing Predictions")

    agreement = np.mean(
        centralized_predictions == federated_predictions
    )

    print("Prediction Agreement:", agreement)

    check(
        "Predictions contain only valid classes",
        set(federated_predictions).issubset(expected_classes)
    )

    # 8. Final report

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print("Total checks:", total_checks)
    print("Passed:", total_checks - len(failures))
    print("Failed:", len(failures))

    if failures:

        print("\nIssues found:")

        for failure in failures:
            print("-", failure)

    else:

        print("\nAll validation checks passed!")

    print("\nPrediction Agreement:", agreement)

    print("=" * 60)


if __name__ == "__main__":
    main()