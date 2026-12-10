from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Participant Integration Audit")
print("=" * 60)


def main():

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    original_path = (
        processed_folder / "merged_dataset.csv"
    )

    participant_path = (
        processed_folder / "participant_demographics.csv"
    )

    integrated_path = (
        processed_folder
        / "merged_dataset_with_participant_demo.csv"
    )

    # 1. Load datasets

    print("\n1. Loading Datasets")

    original = pd.read_csv(original_path)
    participant = pd.read_csv(participant_path)
    integrated = pd.read_csv(integrated_path)

    # 2. Standardize RID

    for data in [original, participant, integrated]:

        data["RID"] = pd.to_numeric(
            data["RID"],
            errors="coerce"
        ).astype("Int64")

    # 3. Check unmatched participants

    print("\n2. Checking Unmatched Participants")

    original_rids = set(original["RID"].dropna())
    participant_rids = set(participant["RID"].dropna())

    unmatched_rids = sorted(
        original_rids - participant_rids
    )

    print("Unmatched participant RIDs:")
    print(unmatched_rids)

    print("Number of unmatched participants:", len(unmatched_rids))

    # 4. Check missing final demographic values

    print("\n3. Checking Missing Demographic Values")

    for column in [
        "PTGENDER_FINAL",
        "PTDOBYY_FINAL"
    ]:

        missing = integrated[column].isna()

        print("\nVariable:", column)
        print("Missing visits:", missing.sum())

        print(
            "Participants with missing values:",
            integrated.loc[missing, "RID"].nunique()
        )

        print(
            integrated.loc[
                missing,
                ["PHASE", "RID", "VISCODE", column]
            ].to_string(index=False)
        )

    # 5. Inspect unresolved birth-year conflicts

    print("\n4. Inspecting Birth-Year Conflicts")

    conflict_mask = (
        integrated["PTDOBYY_CONFLICT_PARTICIPANT"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    conflict_records = integrated.loc[
        conflict_mask,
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

    print("Conflict visits:", len(conflict_records))

    print(
        "Participants with conflicts:",
        conflict_records["RID"].nunique()
    )

    print(conflict_records.to_string(index=False))

    # 6. Check final dataset structure

    print("\n5. Checking Dataset Integrity")

    print("Original rows:", len(original))
    print("Integrated rows:", len(integrated))

    print(
        "Original visit keys duplicated:",
        original.duplicated(
            subset=["PHASE", "RID", "VISCODE"]
        ).sum()
    )

    print(
        "Integrated visit keys duplicated:",
        integrated.duplicated(
            subset=["PHASE", "RID", "VISCODE"]
        ).sum()
    )

    print(
        "Row count preserved:",
        len(original) == len(integrated)
    )

    # 7. Save audit report

    print("\n6. Saving Audit Report")

    unmatched_mask = integrated["RID"].isin(
        unmatched_rids
    )

    gender_missing = integrated["PTGENDER_FINAL"].isna()
    dob_missing = integrated["PTDOBYY_FINAL"].isna()

    audit_mask = (
        unmatched_mask
        | gender_missing
        | dob_missing
        | conflict_mask
    )

    audit = integrated.loc[
        audit_mask,
        [
            "PHASE",
            "RID",
            "VISCODE",
            "PTGENDER_FINAL",
            "PTDOBYY_FINAL",
            "PTGENDER_CONFLICT_PARTICIPANT",
            "PTDOBYY_CONFLICT_PARTICIPANT"
        ]
    ].copy()

    audit["UNMATCHED_PARTICIPANT"] = unmatched_mask[audit_mask].values
    audit["MISSING_GENDER"] = gender_missing[audit_mask].values
    audit["MISSING_BIRTH_YEAR"] = dob_missing[audit_mask].values
    audit["BIRTH_YEAR_CONFLICT"] = conflict_mask[audit_mask].values

    report_path = (
        processed_folder
        / "participant_integration_audit.csv"
    )

    audit.to_csv(
        report_path,
        index=False
    )

    print("Audit report saved:", report_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Integration Audit Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()