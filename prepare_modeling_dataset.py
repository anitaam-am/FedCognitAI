from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Modeling Dataset Preparation")
print("=" * 60)


def main():

    # --------------------------------------------------
    # 1. Set Project Paths
    # --------------------------------------------------

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    input_path = (
        processed_folder
        / "merged_dataset_with_participant_demo.csv"
    )

    output_path = (
        processed_folder
        / "modeling_dataset.csv"
    )

    # --------------------------------------------------
    # 2. Load Dataset
    # --------------------------------------------------

    print("\n1. Loading Dataset")

    df = pd.read_csv(
        input_path,
        low_memory=False
    )

    print("Original dataset shape:", df.shape)

    # --------------------------------------------------
    # 3. Check Required Columns
    # --------------------------------------------------

    print("\n2. Checking Required Columns")

    required_columns = [
        "RID",
        "PHASE",
        "VISCODE",
        "EXAMDATE",
        "DIAGNOSIS"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("All required columns are available.")

    # --------------------------------------------------
    # 4. Standardize Variables
    # --------------------------------------------------

    print("\n3. Standardizing Variables")

    df["RID"] = pd.to_numeric(
        df["RID"],
        errors="coerce"
    )

    df["EXAMDATE_DT"] = pd.to_datetime(
        df["EXAMDATE"],
        errors="coerce"
    )

    df["DIAGNOSIS"] = pd.to_numeric(
        df["DIAGNOSIS"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["RID", "EXAMDATE_DT"]
    ).copy()

    print("Remaining records:", len(df))

    # --------------------------------------------------
    # --------------------------------------------------
    # 4. Audit Date Consistency
    # --------------------------------------------------

    print("\n4. Auditing Date Consistency")

    for date_column in [
        "DEMOGRAPHIC_VISDATE",
        "VISDATE"
    ]:

        if date_column in df.columns:
            comparison_date = pd.to_datetime(
                df[date_column],
                errors="coerce"
            )

            date_difference = (
                    comparison_date - df["EXAMDATE_DT"]
            ).dt.days

            print("\nDate variable:", date_column)

            print(
                "Missing dates:",
                date_difference.isna().sum()
            )

            print(
                "Same-day dates:",
                (date_difference == 0).sum()
            )

            print(
                "More than 30 days earlier:",
                (date_difference < -30).sum()
            )

            print(
                "More than 30 days later:",
                (date_difference > 30).sum()
            )

            print(
                "\nDate difference statistics:"
            )

            print(date_difference.describe())

    # --------------------------------------------------
    # 5. Audit Same-Day Visits
    # --------------------------------------------------

    print("\n5. Auditing Same-Day Visits")

    same_day_sizes = (
        df.groupby(
            ["RID", "EXAMDATE_DT"]
        ).size()
    )

    same_day_keys = same_day_sizes[
        same_day_sizes > 1
        ]

    print(
        "Number of duplicated participant-date groups:",
        len(same_day_keys)
    )

    print(
        "Number of records in these groups:",
        same_day_keys.sum()
    )

    if not same_day_keys.empty:

        same_day_records = df.merge(
            same_day_keys.rename(
                "RECORD_COUNT"
            ).reset_index(),
            on=["RID", "EXAMDATE_DT"],
            how="inner"
        )

        columns_to_show = [
            "PHASE",
            "RID",
            "VISCODE",
            "EXAMDATE",
            "DIAGNOSIS",
            "RECORD_COUNT"
        ]

        print("\nSample Same-Day Records:")

        print(
            same_day_records[
                columns_to_show
            ].to_string(index=False)
        )

        # Check conflicting diagnoses

        diagnosis_counts = (
            same_day_records.groupby(
                ["RID", "EXAMDATE_DT"]
            )["DIAGNOSIS"].nunique()
        )

        conflicts = diagnosis_counts[
            diagnosis_counts > 1
            ]

        print(
            "\nSame-day groups with conflicting diagnoses:",
            len(conflicts)
        )

        if not conflicts.empty:
            conflict_records = same_day_records.merge(
                conflicts.rename(
                    "DIAGNOSIS_COUNT"
                ).reset_index(),
                on=["RID", "EXAMDATE_DT"],
                how="inner"
            )

            print("\nConflicting Diagnosis Records:")

            print(
                conflict_records[
                    [
                        "PHASE",
                        "RID",
                        "VISCODE",
                        "EXAMDATE",
                        "DIAGNOSIS",
                        "DIAGNOSIS_COUNT"
                    ]
                ].to_string(index=False)
            )

        # Save audit report

        report_path = (
                processed_folder / "same_day_visit_audit.csv"
        )

        same_day_records.to_csv(
            report_path,
            index=False
        )

        print("\nAudit report saved:", report_path)
    print("\nDate Audit Completed!")
    # --------------------------------------------------
    # 7. Prepare Demographic Features
    # --------------------------------------------------

    print("\n6. Preparing Demographic Features")

    birth_column = (
        "PTDOBYY_FINAL"
        if "PTDOBYY_FINAL" in df.columns
        else "PTDOBYY"
    )

    birth_values = df[birth_column]

    # First, interpret values as numeric birth years
    numeric_birth_year = pd.to_numeric(
        birth_values,
        errors="coerce"
    )

    birth_year = numeric_birth_year.where(
        numeric_birth_year.between(1900, 2100)
    )

    # Parse actual date strings when available
    parsed_birth_dates = pd.to_datetime(
        birth_values.where(birth_year.isna()),
        errors="coerce"
    )

    birth_year = birth_year.fillna(
        parsed_birth_dates.dt.year
    )
    # Handle unresolved birth-year conflicts

    conflict_column = "PTDOBYY_CONFLICT_PARTICIPANT"

    if conflict_column in df.columns:

        conflict_mask = (
            df[conflict_column]
            .astype("string")
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        birth_year = birth_year.mask(
            conflict_mask
        )

    df["AGE"] = (
        df["EXAMDATE_DT"].dt.year - birth_year
    )

    df.loc[
        ~df["AGE"].between(18, 110),
        "AGE"
    ] = pd.NA

    # Gender

    gender_column = next(
        (
            col for col in [
                "PTGENDER_FINAL",
                "PTGENDER"
            ]
            if col in df.columns
        ),
        None
    )

    if gender_column:
        df["PTGENDER_FEATURE"] = pd.to_numeric(
            df[gender_column],
            errors="coerce"
        )
    else:
        df["PTGENDER_FEATURE"] = pd.NA

    # Education

    education_column = next(
        (
            col for col in [
                "PTEDUCAT_FINAL",
                "PTEDUCAT"
            ]
            if col in df.columns
        ),
        None
    )

    if education_column:
        df["PTEDUCAT_FEATURE"] = pd.to_numeric(
            df[education_column],
            errors="coerce"
        )
    else:
        df["PTEDUCAT_FEATURE"] = pd.NA

    # MMSE

    if "MMSCORE" in df.columns:

        df["MMSCORE_FEATURE"] = pd.to_numeric(
            df["MMSCORE"],
            errors="coerce"
        )

        invalid_mmse = ~df[
            "MMSCORE_FEATURE"
        ].between(0, 30)

        df.loc[
            invalid_mmse,
            "MMSCORE_FEATURE"
        ] = pd.NA

        # Do not use scores without a verifiable
        # MMSE visit date.

        if "VISDATE" in df.columns:

            mmse_date = pd.to_datetime(
                df["VISDATE"],
                errors="coerce"
            )

            mmse_date_difference = (
                    mmse_date - df["EXAMDATE_DT"]
            ).dt.days

            valid_mmse_date = (
                    mmse_date.notna()
                    & mmse_date_difference.between(-30, 0)
            )

            df.loc[
                ~valid_mmse_date,
                "MMSCORE_FEATURE"
            ] = pd.NA

    else:
        df["MMSCORE_FEATURE"] = pd.NA

    # --------------------------------------------------
    # 8. Prepare Current Diagnosis
    # --------------------------------------------------

    print("\n7. Preparing Current Diagnosis")

    valid_diagnoses = [1, 2, 3]

    df["CURRENT_DIAGNOSIS"] = (
        df["DIAGNOSIS"].where(
            df["DIAGNOSIS"].isin(
                valid_diagnoses
            )
        )
    )

    # --------------------------------------------------
    # --------------------------------------------------
    # 9. Resolve Same-Day Participant Records
    # --------------------------------------------------

    print("\n8. Resolving Same-Day Participant Records")

    visit_keys = ["RID", "EXAMDATE_DT"]

    # Identify same-day groups with conflicting diagnoses

    diagnosis_counts = (
        df.groupby(visit_keys)["CURRENT_DIAGNOSIS"].nunique()
    )

    conflicting_keys = diagnosis_counts[
        diagnosis_counts > 1
        ].index

    conflict_mask = pd.MultiIndex.from_frame(
        df[visit_keys]
    ).isin(conflicting_keys)

    conflict_records = df.loc[conflict_mask].copy()

    # Save conflicting records

    conflict_report_path = (
            processed_folder / "same_day_conflicting_diagnoses.csv"
    )

    conflict_records.to_csv(
        conflict_report_path,
        index=False
    )

    print(
        "Conflicting participant-date groups:",
        len(conflicting_keys)
    )

    print(
        "Records in conflicting groups:",
        len(conflict_records)
    )

    print(
        "Conflict report saved:",
        conflict_report_path
    )

    # Select the most complete record from each date

    df["_IS_CONFLICT"] = conflict_mask

    df["_HAS_DIAGNOSIS"] = (
        df["CURRENT_DIAGNOSIS"].notna().astype(int)
    )

    feature_columns = [
        "AGE",
        "PTGENDER_FEATURE",
        "PTEDUCAT_FEATURE",
        "MMSCORE_FEATURE"
    ]

    df["_FEATURE_COMPLETENESS"] = (
        df[feature_columns].notna().sum(axis=1)
    )

    df = df.sort_values(
        [
            "RID",
            "EXAMDATE_DT",
            "_HAS_DIAGNOSIS",
            "_FEATURE_COMPLETENESS"
        ],
        ascending=[True, True, False, False],
        kind="mergesort"
    )

    # Keep one record per participant and date

    df = df.drop_duplicates(
        subset=visit_keys,
        keep="first"
    ).copy()

    # Mark conflicting diagnoses as unknown

    df.loc[
        df["_IS_CONFLICT"],
        "CURRENT_DIAGNOSIS"
    ] = pd.NA

    df = df.drop(
        columns=[
            "_IS_CONFLICT",
            "_HAS_DIAGNOSIS",
            "_FEATURE_COMPLETENESS"
        ]
    )

    print(
        "Records after same-day resolution:",
        len(df)
    )

    print(
        "Unique participant-date records:",
        df.duplicated(visit_keys).sum()
    )

    # Final chronological sorting

    df = df.sort_values(
        ["RID", "EXAMDATE_DT"],
        kind="mergesort"
    ).copy()

    # --------------------------------------------------
    # 10. Create Future Diagnosis Target
    # --------------------------------------------------

    print("\n9. Creating Future Diagnosis Target")

    grouped = df.groupby(
        "RID",
        sort=False
    )

    df["TARGET_NEXT_DIAGNOSIS"] = (
        grouped["CURRENT_DIAGNOSIS"]
        .shift(-1)
    )

    df["TARGET_NEXT_DATE"] = (
        grouped["EXAMDATE_DT"]
        .shift(-1)
    )

    df["DAYS_TO_NEXT_VISIT"] = (
        df["TARGET_NEXT_DATE"]
        - df["EXAMDATE_DT"]
    ).dt.days

    # --------------------------------------------------
    # 11. Select Valid Prediction Samples
    # --------------------------------------------------

    print("\n10. Selecting Valid Prediction Samples")

    candidates = df.loc[
        df["CURRENT_DIAGNOSIS"].isin(valid_diagnoses)
        & df["TARGET_NEXT_DIAGNOSIS"].isin(valid_diagnoses)
        & (df["DAYS_TO_NEXT_VISIT"] > 0)
        ].copy()

    candidates["TARGET_NEXT_DIAGNOSIS"] = (
        candidates["TARGET_NEXT_DIAGNOSIS"]
        .astype("Int64")
    )

    # --------------------------------------------------
    # 12. Create Diagnosis Labels
    # --------------------------------------------------

    candidates["TARGET_NEXT_LABEL"] = (
        candidates["TARGET_NEXT_DIAGNOSIS"]
        .map({
            1: "CN",
            2: "MCI",
            3: "AD"
        })
    )

    # --------------------------------------------------
    # 13. Select Modeling Columns
    # --------------------------------------------------

    print("\n11. Selecting Modeling Variables")

    modeling_columns = [
        "RID",
        "PHASE",
        "VISCODE",
        "EXAMDATE_DT",
        "AGE",
        "PTGENDER_FEATURE",
        "PTEDUCAT_FEATURE",
        "MMSCORE_FEATURE",
        "CURRENT_DIAGNOSIS",
        "TARGET_NEXT_DATE",
        "DAYS_TO_NEXT_VISIT",
        "TARGET_NEXT_DIAGNOSIS",
        "TARGET_NEXT_LABEL"
    ]

    modeling_dataset = candidates[
        modeling_columns
    ].copy()

    modeling_dataset = modeling_dataset.rename(
        columns={
            "EXAMDATE_DT": "CURRENT_VISIT_DATE"
        }
    )

    # --------------------------------------------------
    # 14. Validate Modeling Dataset
    # --------------------------------------------------

    print("\n12. Validating Modeling Dataset")

    print(
        "Modeling dataset shape:",
        modeling_dataset.shape
    )

    print(
        "Unique participants:",
        modeling_dataset["RID"].nunique()
    )

    print(
        "\nTarget distribution:"
    )

    print(
        modeling_dataset[
            "TARGET_NEXT_LABEL"
        ].value_counts()
    )

    print(
        "\nMissing values:"
    )

    print(
        modeling_dataset.isna().sum()
    )

    print(
        "\nDuplicate participant-date records:",
        modeling_dataset.duplicated(
            ["RID", "CURRENT_VISIT_DATE"]
        ).sum()
    )

    # --------------------------------------------------
    # 15. Save Modeling Dataset
    # --------------------------------------------------

    print("\n13. Saving Modeling Dataset")

    modeling_dataset.to_csv(
        output_path,
        index=False
    )

    print("Dataset saved successfully!")
    print("Output:", output_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Modeling Dataset Preparation Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()