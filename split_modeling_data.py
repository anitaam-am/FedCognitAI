from pathlib import Path
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


print("=" * 60)
print("FedCognitAI - Train Test Split")
print("=" * 60)


def main():

    # 1. Set project paths

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    input_path = (
        processed_folder / "modeling_dataset.csv"
    )

    train_path = (
        processed_folder / "train_dataset.csv"
    )

    test_path = (
        processed_folder / "test_dataset.csv"
    )

    # 2. Load modeling dataset

    print("\n1. Loading Modeling Dataset")

    df = pd.read_csv(
        input_path,
        low_memory=False
    )

    print("Dataset shape:", df.shape)

    # 3. Check required columns

    print("\n2. Checking Required Columns")

    required_columns = [
        "RID",
        "TARGET_NEXT_LABEL"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("Required columns are available.")

    # 4. Remove records without group or target

    df = df.dropna(
        subset=["RID", "TARGET_NEXT_LABEL"]
    ).copy()

    # 5. Split by participant

    print("\n3. Splitting Participants")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            df,
            groups=df["RID"]
        )
    )

    train_df = df.iloc[
        train_indices
    ].copy()

    test_df = df.iloc[
        test_indices
    ].copy()

    # 6. Validate participant separation

    print("\n4. Checking Participant Separation")

    train_rids = set(train_df["RID"])
    test_rids = set(test_df["RID"])

    overlap = train_rids.intersection(
        test_rids
    )

    print(
        "Overlapping participants:",
        len(overlap)
    )

    if len(overlap) > 0:
        raise ValueError(
            "Participant leakage detected!"
        )

    print("No participant leakage detected.")

    # 7. Display split results

    print("\n5. Split Results")

    print(
        "Training records:",
        len(train_df)
    )

    print(
        "Testing records:",
        len(test_df)
    )

    print(
        "Training participants:",
        len(train_rids)
    )

    print(
        "Testing participants:",
        len(test_rids)
    )

    # 8. Check target distributions

    print("\n6. Training Target Distribution")

    print(
        train_df["TARGET_NEXT_LABEL"].value_counts()
    )

    print("\nTraining Target Percentages")

    print(
        train_df["TARGET_NEXT_LABEL"]
        .value_counts(normalize=True) * 100
    )

    print("\n7. Testing Target Distribution")

    print(
        test_df["TARGET_NEXT_LABEL"].value_counts()
    )

    print("\nTesting Target Percentages")

    print(
        test_df["TARGET_NEXT_LABEL"]
        .value_counts(normalize=True) * 100
    )

    # 9. Save datasets

    print("\n8. Saving Train and Test Datasets")

    train_df.to_csv(
        train_path,
        index=False
    )

    test_df.to_csv(
        test_path,
        index=False
    )

    print("Training dataset saved:", train_path)
    print("Testing dataset saved:", test_path)

    print("\nTrain/Test Split Completed Successfully!")

    print("=" * 60)


if __name__ == "__main__":
    main()
