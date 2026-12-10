from pathlib import Path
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
print("FedCognitAI - Centralized Machine Learning")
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
        models_folder / "centralized_model.joblib"
    )

    models_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 2. Load Training and Testing Data
    # --------------------------------------------------

    print("\n1. Loading Datasets")

    train_df = pd.read_csv(
        train_path
    )

    test_df = pd.read_csv(
        test_path
    )

    print("Training dataset:", train_df.shape)
    print("Testing dataset:", test_df.shape)

    # --------------------------------------------------
    # 3. Define Features and Target
    # --------------------------------------------------

    print("\n2. Selecting Features and Target")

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

    X_train = train_df[feature_columns].copy()
    X_test = test_df[feature_columns].copy()

    y_train = train_df[target_column]
    y_test = test_df[target_column]

    print("Features:", feature_columns)
    print("Target:", target_column)

    # --------------------------------------------------
    # 4. Numerical Preprocessing
    # --------------------------------------------------

    print("\n3. Preparing Numerical Features")

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # --------------------------------------------------
    # 5. Categorical Preprocessing
    # --------------------------------------------------

    print("\n4. Preparing Categorical Features")

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # --------------------------------------------------
    # 6. Combine Preprocessing Pipelines
    # --------------------------------------------------

    print("\n5. Combining Preprocessing Pipelines")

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

    # --------------------------------------------------
    # 7. Define Centralized Model
    # --------------------------------------------------

    print("\n6. Creating Centralized Model")

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=0.0001,
                    learning_rate="constant",
                    eta0=0.01,
                    max_iter=20,
                    tol=None,
                    random_state=42
                )
            )
        ]
    )

    # --------------------------------------------------
    # 8. Train Model
    # --------------------------------------------------

    print("\n7. Training Centralized Model")

    model.fit(
        X_train,
        y_train
    )

    print("Model training completed.")

    # --------------------------------------------------
    # 9. Generate Predictions
    # --------------------------------------------------

    print("\n8. Generating Predictions")

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # --------------------------------------------------
    # 10. Evaluate Model
    # --------------------------------------------------

    print("\n9. Model Evaluation")

    print("\nTraining Performance")

    print(
        "Accuracy:",
        accuracy_score(y_train, y_train_pred)
    )

    print(
        "Macro F1:",
        f1_score(
            y_train,
            y_train_pred,
            average="macro"
        )
    )

    print("\nTesting Performance")

    print(
        "Accuracy:",
        accuracy_score(y_test, y_test_pred)
    )

    print(
        "Precision (Macro):",
        precision_score(
            y_test,
            y_test_pred,
            average="macro",
            zero_division=0
        )
    )

    print(
        "Recall (Macro):",
        recall_score(
            y_test,
            y_test_pred,
            average="macro",
            zero_division=0
        )
    )

    print(
        "F1-score (Macro):",
        f1_score(
            y_test,
            y_test_pred,
            average="macro"
        )
    )

    # --------------------------------------------------
    # 11. Classification Report
    # --------------------------------------------------

    print("\n10. Classification Report")

    print(
        classification_report(
            y_test,
            y_test_pred,
            zero_division=0
        )
    )

    # --------------------------------------------------
    # 12. Confusion Matrix
    # --------------------------------------------------

    print("\n11. Confusion Matrix")

    print(
        confusion_matrix(
            y_test,
            y_test_pred,
            labels=model.classes_
        )
    )

    # --------------------------------------------------
    # 13. Save Trained Model
    # --------------------------------------------------

    print("\n12. Saving Centralized Model")

    joblib.dump(
        model,
        model_path
    )

    print("Model saved successfully!")
    print("Output:", model_path)

    print("\nCentralized Training Completed!")

    print("=" * 60)


if __name__ == "__main__":
    main()