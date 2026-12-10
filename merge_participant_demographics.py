from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Participant Demographic Integration")
print("=" * 60)


def main():

    # 1. Set paths

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    merged_path = (
        processed_folder / "merged_dataset.csv"
    )

    participant_path = (
        processed_folder / "participant_demographics.csv"
    )

    output_path = (
        processed_folder / "merged_dataset_with_participant_demo.csv"
    )

    # 2. Load datasets

    print("\n1. Loading Datasets")

    merged = pd.read_csv(
        merged_path,
        low_memory=False
    )

    participant_demo = pd.read_csv(
        participant_path,
        low_memory=False
    )

    print("Merged dataset:", merged.shape)
    print("Participant demographics:", participant_demo.shape)

    # 3. Validate required columns

    print("\n2. Checking Required Columns")

    required_merged = ["RID", "PHASE", "VISCODE"]

    required_participant = [
        "RID",
        "PTGENDER",
        "PTDOBYY",
        "PTGENDER_CONFLICT",
        "PTDOBYY_CONFLICT"
    ]

    for column in required_merged:
        if column not in merged.columns:
            raise ValueError(
                f"Missing column in merged dataset: {column}"
            )

    for column in required_participant:
        if column not in participant_demo.columns:
            raise ValueError(
                f"Missing participant column: {column}"
            )

    # 4. Standardize RID

    print("\n3. Standardizing RID")

    merged["RID"] = pd.to_numeric(
        merged["RID"],
        errors="coerce"
    ).astype("Int64")

    participant_demo["RID"] = pd.to_numeric(
        participant_demo["RID"],
        errors="coerce"
    ).astype("Int64")

    if merged["RID"].isna().any():
        raise ValueError("Missing RID in merged dataset.")

    if participant_demo["RID"].isna().any():
        raise ValueError("Missing RID in participant dataset.")

    if participant_demo["RID"].duplicated().any():
        raise ValueError("Duplicate participant RIDs found.")

    # 5. Create participant-level lookup

    print("\n4. Preparing Participant-Level Lookup")

    participant_lookup = (
        participant_demo.set_index("RID")
    )

    # 6. Map stable demographic variables

    print("\n5. Mapping Participant Demographics")

    columns_to_map = [
        "PTGENDER",
        "PTDOBYY",
        "PTGENDER_CONFLICT",
        "PTDOBYY_CONFLICT"
    ]

    for column in columns_to_map:

        new_column = f"{column}_PARTICIPANT"

        merged[new_column] = (
            merged["RID"].map(
                participant_lookup[column]
            )
        )

    print("Participant-level variables mapped.")

    # 7. Create final demographic variables

    print("\n6. Creating Final Demographic Variables")

    merged["PTGENDER_FINAL"] = (
        merged["PTGENDER"].combine_first(
            merged["PTGENDER_PARTICIPANT"]
        )
    )

    merged["PTDOBYY_FINAL"] = (
        merged["PTDOBYY"].combine_first(
            merged["PTDOBYY_PARTICIPANT"]
        )
    )

    # 8. Check participant matching

    print("\n7. Checking Participant Matching")

    matched_mask = merged["RID"].isin(
        participant_demo["RID"]
    )

    print(
        "Matched visits:",
        matched_mask.sum()
    )

    print(
        "Unmatched visits:",
        (~matched_mask).sum()
    )

    print(
        "Matched participants:",
        merged.loc[matched_mask, "RID"].nunique()
    )

    print(
        "Unmatched participants:",
        merged.loc[~matched_mask, "RID"].nunique()
    )

    # 9. Check final demographic missing values

    print("\n8. Checking Final Demographic Values")

    for column in [
        "PTGENDER_FINAL",
        "PTDOBYY_FINAL"
    ]:

        print(
            column,
            "Missing:",
            merged[column].isna().sum()
        )

    # 10. Check unresolved conflicts

    print("\n9. Checking Unresolved Conflicts")

    print(
        "PTGENDER conflict visits:",
        merged["PTGENDER_CONFLICT_PARTICIPANT"].fillna(False).sum()
    )

    print(
        "PTDOBYY conflict visits:",
        merged["PTDOBYY_CONFLICT_PARTICIPANT"].fillna(False).sum()
    )

    # 11. Inspect RID 6014

    print("\n10. Inspecting RID 6014")

    participant = merged.loc[
        merged["RID"] == 6014,
        [
            "PHASE",
            "RID",
            "VISCODE",
            "PTDOBYY",
            "PTDOBYY_PARTICIPANT",
            "PTDOBYY_FINAL",
            "PTDOBYY_CONFLICT_PARTICIPANT"
        ]
    ]

    print(
        participant.to_string(index=False)
    )

    # 12. Final validation

    print("\n11. Final Dataset Validation")

    print("Original merged shape:", pd.read_csv(
        merged_path,
        usecols=["RID"]
    ).shape)

    print("Final dataset shape:", merged.shape)

    print(
        "Duplicate visit keys:",
        merged.duplicated(
            subset=["PHASE", "RID", "VISCODE"]
        ).sum()
    )

    # 13. Save output

    print("\n12. Saving Final Integrated Dataset")

    merged.to_csv(
        output_path,
        index=False
    )

    print("Dataset saved successfully!")
    print("Output:", output_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Participant Integration Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()