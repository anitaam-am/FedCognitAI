from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Participant Demographic Preparation")
print("=" * 60)


def main():

    # 1. Set paths

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    input_path = (
        processed_folder / "demographic_visits.csv"
    )

    output_path = (
        processed_folder / "participant_demographics.csv"
    )

    exceptions_path = (
        processed_folder / "participant_demographic_exceptions.csv"
    )

    # 2. Load dataset

    print("\n1. Loading Demographic Dataset")

    demo = pd.read_csv(input_path, low_memory=False)

    print("Dataset shape:", demo.shape)

    # 3. Check required columns

    required_columns = [
        "RID",
        "PHASE",
        "PTGENDER",
        "PTDOBYY",
        "PTDOB",
        "PTEDUCAT"
    ]

    missing = [
        col for col in required_columns
        if col not in demo.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # 4. Standardize RID

    print("\n2. Standardizing RID")

    demo["RID"] = pd.to_numeric(
        demo["RID"],
        errors="coerce"
    ).astype("Int64")

    if demo["RID"].isna().any():
        raise ValueError("Missing or invalid RID values.")

    print("RID standardized successfully.")

    # 5. Extract participant-level demographics

    print("\n3. Creating Participant-Level Dataset")

    participant_records = []

    for rid, group in demo.groupby("RID"):

        record = {
            "RID": rid,
            "N_RECORDS": len(group),
            "N_PHASES": group["PHASE"].nunique(),
            "PHASES": " | ".join(
                sorted(group["PHASE"].dropna().astype(str).unique())
            )
        }

        # Extract stable variables

        for column in ["PTGENDER", "PTDOBYY"]:

            values = group[column].dropna().unique()

            if len(values) == 1:
                record[column] = values[0]

            else:
                record[column] = pd.NA

            record[f"{column}_CONFLICT"] = (
                len(values) > 1
            )

        participant_records.append(record)

    participant_demo = pd.DataFrame(
        participant_records
    )

    # 6. Create demographic conflict report

    print("\n4. Creating Conflict Report")

    exception_records = []

    audit_columns = [
        "PTGENDER",
        "PTDOBYY",
        "PTDOB",
        "PTEDUCAT"
    ]

    for rid, group in demo.groupby("RID"):

        for column in audit_columns:

            values = (
                group[column]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
            )

            if len(values) > 1:

                exception_records.append({
                    "RID": rid,
                    "VARIABLE": column,
                    "UNIQUE_VALUES": len(values),
                    "VALUES": " | ".join(values),
                    "RECORDS": len(group)
                })

    exceptions = pd.DataFrame(
        exception_records,
        columns=[
            "RID",
            "VARIABLE",
            "UNIQUE_VALUES",
            "VALUES",
            "RECORDS"
        ]
    )

    # 7. Validate participant dataset

    print("\n5. Validating Participant Dataset")

    print(
        "Original demographic participants:",
        demo["RID"].nunique()
    )

    print(
        "Prepared participants:",
        len(participant_demo)
    )

    print(
        "Duplicate RIDs:",
        participant_demo["RID"].duplicated().sum()
    )

    print(
        "PTGENDER conflicts:",
        participant_demo["PTGENDER_CONFLICT"].sum()
    )

    print(
        "PTDOBYY conflicts:",
        participant_demo["PTDOBYY_CONFLICT"].sum()
    )

    if participant_demo["RID"].duplicated().any():
        raise ValueError("Duplicate participant RIDs found.")

    if len(participant_demo) != demo["RID"].nunique():
        raise ValueError("Participant count mismatch.")

    # 8. Save outputs

    print("\n6. Saving Output Files")

    participant_demo.to_csv(
        output_path,
        index=False
    )

    exceptions.to_csv(
        exceptions_path,
        index=False
    )

    print("Participant dataset saved:", output_path)

    print("Exception report saved:", exceptions_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Preparation Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()