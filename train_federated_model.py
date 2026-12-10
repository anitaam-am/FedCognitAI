from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import SGDClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


print("=" * 60)
print("FedCognitAI - Federated Learning with FedAvg")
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

    train_path = (
        processed_folder / "train_dataset.csv"
    )

    test_path = (
        processed_folder / "test_dataset.csv"
    )

    model_path = (
        models_folder / "federated_model.joblib"
    )

    assignment_path = (
        processed_folder / "client_assignments.csv"
    )

    metrics_path = (
        processed_folder / "federated_metrics.csv"
    )

    models_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 2. Define Federated Learning Settings
    # --------------------------------------------------

    print("\n1. Setting Federated Learning Parameters")

    NUM_CLIENTS = 3

    COMMUNICATION_ROUNDS = 20

    LOCAL_EPOCHS = 1

    RANDOM_STATE = 42

    print("Number of clients:", NUM_CLIENTS)
    print("Communication rounds:", COMMUNICATION_ROUNDS)
    print("Local epochs:", LOCAL_EPOCHS)

    # --------------------------------------------------
    # 3. Load Training and Testing Data
    # --------------------------------------------------

    print("\n2. Loading Datasets")

    train_df = pd.read_csv(
        train_path
    ).reset_index(drop=True)

    test_df = pd.read_csv(
        test_path
    ).reset_index(drop=True)

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    # --------------------------------------------------
    # 4. Define Features and Target
    # --------------------------------------------------

    print("\n3. Selecting Features and Target")

    numerical_features = [
        "AGE",
        "PTEDUCAT_FEATURE",
        "MMSCORE_FEATURE"
    ]

    categorical_features = [
        "PTGENDER_FEATURE",
        "CURRENT_DIAGNOSIS"
    ]

    feature_columns = (
        numerical_features
        + categorical_features
    )

    target_column = "TARGET_NEXT_LABEL"

    required_columns = (
        ["RID", target_column]
        + feature_columns
    )

    for column in required_columns:

        if column not in train_df.columns:
            raise ValueError(
                f"Missing training column: {column}"
            )

        if column not in test_df.columns:
            raise ValueError(
                f"Missing testing column: {column}"
            )

    train_df["RID"] = pd.to_numeric(
        train_df["RID"],
        errors="raise"
    )

    test_df["RID"] = pd.to_numeric(
        test_df["RID"],
        errors="raise"
    )

    X_train = train_df[feature_columns].copy()

    X_test = test_df[feature_columns].copy()

    y_train = train_df[target_column]

    y_test = test_df[target_column]

    classes = np.unique(
        y_train.to_numpy()
    )

    print("Features:", feature_columns)
    print("Target:", target_column)
    print("Classes:", classes)

    # --------------------------------------------------
    # 5. Prepare Shared Preprocessing Pipeline
    # --------------------------------------------------

    print("\n4. Preparing Features")

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    X_train_processed = (
        preprocessor.fit_transform(X_train)
    )

    X_test_processed = (
        preprocessor.transform(X_test)
    )

    print(
        "Processed training features:",
        X_train_processed.shape
    )

    print(
        "Processed testing features:",
        X_test_processed.shape
    )

    # --------------------------------------------------
    # 6. Create Three Clients
    # --------------------------------------------------

    print("\n5. Creating Federated Clients")

    participant_ids = (
        train_df["RID"]
        .dropna()
        .unique()
        .copy()
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    rng.shuffle(participant_ids)

    client_participants = np.array_split(
        participant_ids,
        NUM_CLIENTS
    )

    client_data = []

    assignment_records = []

    for client_id, client_rids in enumerate(
        client_participants,
        start=1
    ):

        mask = (
            train_df["RID"]
            .isin(client_rids)
            .to_numpy()
        )

        client_X = X_train_processed[mask]

        client_y = y_train.to_numpy()[mask]

        client_data.append({
            "client_id": client_id,
            "X": client_X,
            "y": client_y,
            "num_samples": len(client_y)
        })

        print(
            f"Client {client_id}: "
            f"{len(client_rids)} participants, "
            f"{len(client_y)} records"
        )

        for rid in client_rids:

            assignment_records.append({
                "RID": rid,
                "CLIENT_ID": client_id
            })
    # Check target distribution across clients

    print("\nClient Target Distributions")

    for client in client_data:
        client_id = client["client_id"]

        client_y = pd.Series(
            client["y"]
        )

        print(f"\nClient {client_id}:")

        print(
            client_y.value_counts()
            .reindex(classes, fill_value=0)
        )
    # Save client assignments

    assignment_df = pd.DataFrame(
        assignment_records
    )

    assignment_df.to_csv(
        assignment_path,
        index=False
    )

    # --------------------------------------------------
    # 7. Check Participant Separation
    # --------------------------------------------------

    print("\n6. Checking Client Separation")

    client_sets = [
        set(rids)
        for rids in client_participants
    ]

    for i in range(NUM_CLIENTS):

        for j in range(i + 1, NUM_CLIENTS):

            overlap = (
                client_sets[i]
                & client_sets[j]
            )

            if overlap:
                raise ValueError(
                    "Participant leakage detected!"
                )

    all_client_rids = set.union(
        *client_sets
    )

    if all_client_rids != set(participant_ids):
        raise ValueError(
            "Some participants were not assigned!"
        )

    print("Overlapping participants: 0")
    print("All participants assigned successfully.")

    print(
        "Client assignments saved:",
        assignment_path
    )

    # --------------------------------------------------
    # 8. Initialize Global Model
    # --------------------------------------------------

    print("\n7. Initializing Global Model")

    global_model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        learning_rate="constant",
        eta0=0.01,
        max_iter=1,
        tol=None,
        random_state=RANDOM_STATE
    )
    # Initialize model with all classes

    global_model.partial_fit(
        X_train_processed[:1],
        y_train.iloc[:1],
        classes=classes
    )

    # Start with zero model parameters

    global_model.coef_ = np.zeros_like(
        global_model.coef_
    )

    global_model.intercept_ = np.zeros_like(
        global_model.intercept_
    )

    print("Global model initialized.")
    print("Number of classes:", len(classes))
    print(
        "Number of features:",
        X_train_processed.shape[1]
    )

    # --------------------------------------------------
    # 9. Federated Training with FedAvg
    # --------------------------------------------------

    print("\n8. Starting Federated Training")

    for round_number in range(
        1,
        COMMUNICATION_ROUNDS + 1
    ):

        print(
            f"\nCommunication Round "
            f"{round_number}/{COMMUNICATION_ROUNDS}"
        )

        local_models = []

        client_weights = []

        # Local training on each client

        for client in client_data:

            client_id = client["client_id"]

            client_X = client["X"]

            client_y = client["y"]

            local_model = deepcopy(
                global_model
            )

            # Local training

            for epoch in range(LOCAL_EPOCHS):

                local_model.partial_fit(
                    client_X,
                    client_y
                )

            if not np.array_equal(
                local_model.classes_,
                classes
            ):
                raise ValueError(
                    "Client class order mismatch!"
                )

            local_models.append(
                local_model
            )

            client_weights.append(
                client["num_samples"]
            )

            print(
                f"Client {client_id} training completed."
            )

        # --------------------------------------------------
        # 10. Aggregate Models with FedAvg
        # --------------------------------------------------

        print("Applying FedAvg...")

        total_samples = sum(
            client_weights
        )

        weights = (
            np.array(client_weights)
            / total_samples
        )

        global_model.coef_ = np.average(
            np.stack([
                model.coef_
                for model in local_models
            ]),
            axis=0,
            weights=weights
        )

        global_model.intercept_ = np.average(
            np.stack([
                model.intercept_
                for model in local_models
            ]),
            axis=0,
            weights=weights
        )


        print(
            "Global model updated successfully."
        )

    print("\nFederated Training Completed!")

    # --------------------------------------------------
    # 11. Generate Predictions
    # --------------------------------------------------

    print("\n9. Generating Predictions")

    y_train_pred = global_model.predict(
        X_train_processed
    )

    y_test_pred = global_model.predict(
        X_test_processed
    )

    # --------------------------------------------------
    # 12. Evaluate Federated Model
    # --------------------------------------------------

    print("\n10. Federated Model Evaluation")

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    train_f1 = f1_score(
        y_train,
        y_train_pred,
        average="macro"
    )

    test_accuracy = accuracy_score(
        y_test,
        y_test_pred
    )

    test_precision = precision_score(
        y_test,
        y_test_pred,
        average="macro",
        zero_division=0
    )

    test_recall = recall_score(
        y_test,
        y_test_pred,
        average="macro",
        zero_division=0
    )

    test_f1 = f1_score(
        y_test,
        y_test_pred,
        average="macro"
    )

    print("\nTraining Performance")

    print("Accuracy:", train_accuracy)
    print("Macro F1:", train_f1)

    print("\nTesting Performance")

    print("Accuracy:", test_accuracy)
    print("Precision (Macro):", test_precision)
    print("Recall (Macro):", test_recall)
    print("F1-score (Macro):", test_f1)

    # --------------------------------------------------
    # 13. Classification Report
    # --------------------------------------------------

    print("\n11. Classification Report")

    print(
        classification_report(
            y_test,
            y_test_pred,
            labels=classes,
            target_names=classes,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # 14. Confusion Matrix
    # --------------------------------------------------

    print("\n12. Confusion Matrix")

    print(
        confusion_matrix(
            y_test,
            y_test_pred,
            labels=classes
        )
    )

    # --------------------------------------------------
    # 15. Save Evaluation Metrics
    # --------------------------------------------------

    metrics_df = pd.DataFrame([{
        "MODEL": "Federated SGDClassifier",
        "NUM_CLIENTS": NUM_CLIENTS,
        "COMMUNICATION_ROUNDS": COMMUNICATION_ROUNDS,
        "LOCAL_EPOCHS": LOCAL_EPOCHS,
        "TRAIN_ACCURACY": train_accuracy,
        "TRAIN_MACRO_F1": train_f1,
        "TEST_ACCURACY": test_accuracy,
        "TEST_PRECISION_MACRO": test_precision,
        "TEST_RECALL_MACRO": test_recall,
        "TEST_MACRO_F1": test_f1
    }])

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    print(
        "\nMetrics saved:",
        metrics_path
    )

    # --------------------------------------------------
    # 16. Save Federated Model
    # --------------------------------------------------

    print("\n13. Saving Federated Model")

    federated_artifact = {
        "preprocessor": preprocessor,
        "model": global_model,
        "feature_columns": feature_columns,
        "classes": classes,
        "num_clients": NUM_CLIENTS,
        "communication_rounds": COMMUNICATION_ROUNDS,
        "local_epochs": LOCAL_EPOCHS
    }

    joblib.dump(
        federated_artifact,
        model_path
    )

    print("Federated model saved successfully!")

    print("Output:", model_path)

    print("\nFederated Learning Completed Successfully!")

    print("=" * 60)


if __name__ == "__main__":
    main()