from pathlib import Path
import pandas as pd
import sys

print("=" * 60)
print("FedCognitAI - Visit-Level Demographic Preparation")
print("=" * 60)

# --------------------------------------------------
# 1. Set project paths
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"
processed_folder = data_folder / "processed"

input_path = (
    data_folder / "All_Subjects_PTDEMOG_06Dec2026.csv"
)

output_path = (
    processed_folder / "demographic_visits.csv"
)

processed_folder.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load original demographic dataset
# --------------------------------------------------

demo = pd.read_csv(
    input_path,
    low_memory=False
)

print("\n1. Original Dataset")
print("Shape:", demo.shape)

# --------------------------------------------------
# 3. Define required columns
# --------------------------------------------------

key_columns = [
    "PHASE",
    "RID",
    "VISCODE"
]

demographic_columns = [
    "PTGENDER",
    "PTEDUCAT",
    "PTDOB",
    "PTDOBYY"
]

required_columns = (
    key_columns
    + ["VISDATE"]
    + demographic_columns
)

missing_columns = [
    col for col in required_columns
    if col not in demo.columns
]

if missing_columns:
    print("Missing required columns:", missing_columns)
    sys.exit(1)

# --------------------------------------------------
# 4. Select relevant columns
# --------------------------------------------------

demo = demo[required_columns].copy()

# --------------------------------------------------
# 5. Standardize merge keys
# --------------------------------------------------

demo["PHASE"] = (
    demo["PHASE"].astype("string").str.strip()
)

demo["VISCODE"] = (
    demo["VISCODE"].astype("string").str.strip()
)

demo["RID"] = pd.to_numeric(
    demo["RID"],
    errors="coerce"
).astype("Int64")

# --------------------------------------------------
# 6. Convert visit dates
# --------------------------------------------------

demo["VISDATE"] = pd.to_datetime(
    demo["VISDATE"],
    errors="coerce",
    format="mixed"
)

# --------------------------------------------------
# 7. Clean demographic variables
# --------------------------------------------------

for column in ["PTGENDER", "PTEDUCAT"]:

    demo[column] = pd.to_numeric(
        demo[column],
        errors="coerce"
    )

    demo[column] = demo[column].mask(
        demo[column].isin([-4, -1])
    )

for column in ["PTDOB", "PTDOBYY"]:

    demo[column] = (
        demo[column]
        .astype("string")
        .str.strip()
    )

    demo[column] = demo[column].replace(
        [
            "",
            "-4",
            "-4.0",
            "-1",
            "-1.0",
            "nan",
            "NaN",
            "None"
        ],
        pd.NA
    )

# --------------------------------------------------
# 8. Check missing values
# --------------------------------------------------

print("\n2. Missing Values")

print(
    demo[
        key_columns + ["VISDATE"] + demographic_columns
    ].isna().sum()
)

# --------------------------------------------------
# 9. Check invalid merge keys
# --------------------------------------------------

print("\n3. Checking Merge Keys")

invalid_keys = demo[key_columns].isna().any(axis=1)

print("Records with missing merge keys:", invalid_keys.sum())

demo = demo.loc[~invalid_keys].copy()

print("Records retained:", len(demo))

# --------------------------------------------------
# 10. Inspect duplicate visit dates
# --------------------------------------------------

print("\n4. Inspecting Duplicate Visit Dates")

date_columns = [
    "PHASE",
    "RID",
    "VISDATE"
]

date_duplicate_mask = (
    demo.duplicated(
        subset=date_columns,
        keep=False
    )
    & demo["VISDATE"].notna()
)

date_duplicate_records = demo.loc[
    date_duplicate_mask
].copy()

date_duplicate_groups = (
    date_duplicate_records
    .groupby(date_columns)
    .ngroups
)

print("Duplicate date groups:", date_duplicate_groups)

print(
    "Rows involved:",
    len(date_duplicate_records)
)

different_visits = (
    date_duplicate_records
    .groupby(date_columns)["VISCODE"]
    .nunique()
    .gt(1)
)

print(
    "Groups with different VISCODE:",
    different_visits.sum()
)

if not date_duplicate_records.empty:

    print("\nSample Duplicate Visit Dates:")

    print(
        date_duplicate_records.head(10).to_string(
            index=False
        )
    )

print(
    "\nThese records are retained because different "
    "VISCODE values represent different visits."
)

# --------------------------------------------------
# 11. Remove completely empty demographic records
# --------------------------------------------------

print("\n5. Removing Empty Demographic Records")

empty_demographics = demo[
    demographic_columns
].isna().all(axis=1)

print(
    "Records with all demographic values missing:",
    empty_demographics.sum()
)

demo = demo.loc[
    ~empty_demographics
].copy()

print("Records retained:", len(demo))

# --------------------------------------------------
# 12. Inspect duplicate visit keys
# --------------------------------------------------

print("\n6. Checking Duplicate Visit Keys")

duplicate_mask = demo.duplicated(
    subset=key_columns,
    keep=False
)

duplicate_records = demo.loc[
    duplicate_mask
].copy()

print(
    "Duplicate visit records:",
    duplicate_records[key_columns].drop_duplicates().shape[0]
)

if not duplicate_records.empty:

    print("\nDuplicate records found.")

    # Save duplicate records for inspection
    duplicate_path = (
        processed_folder / "demographic_visit_duplicates.csv"
    )

    duplicate_records.to_csv(
        duplicate_path,
        index=False
    )

    print("Duplicate report saved to:", duplicate_path)

    # Count demographic completeness
    demo["_COMPLETENESS"] = (
        demo[demographic_columns]
        .notna()
        .sum(axis=1)
    )

    # Keep the most complete record for each visit
    demo = demo.sort_values(
        key_columns + ["_COMPLETENESS"],
        ascending=[True, True, True, False],
        kind="stable"
    )

    demo = demo.drop_duplicates(
        subset=key_columns,
        keep="first"
    )

    demo = demo.drop(
        columns=["_COMPLETENESS"]
    )

    print(
        "Duplicate records resolved using "
        "the most complete record."
    )

# --------------------------------------------------
# 13. Sort by actual visit date
# --------------------------------------------------

print("\n7. Sorting Visit Records")

demo = demo.sort_values(
    ["RID", "VISDATE", "PHASE", "VISCODE"],
    ascending=True,
    na_position="last"
).reset_index(drop=True)

print("Sorting completed.")

# --------------------------------------------------
# 14. Final duplicate validation
# --------------------------------------------------

print("\n8. Final Duplicate Validation")

remaining_duplicates = demo.duplicated(
    subset=key_columns
).sum()

print(
    "Duplicate visit records:",
    remaining_duplicates
)

# --------------------------------------------------
# 15. Final dataset structure
# --------------------------------------------------

final_columns = [
    "PHASE",
    "RID",
    "VISCODE",
    "VISDATE",
    "PTGENDER",
    "PTEDUCAT",
    "PTDOB",
    "PTDOBYY"
]

demo = demo[final_columns].copy()

print("\n9. Prepared Dataset")

print("Shape:", demo.shape)

print(
    "Unique participants:",
    demo["RID"].nunique()
)

print(
    "Unique visit records:",
    len(demo)
)

# --------------------------------------------------
# 16. Check date range
# --------------------------------------------------

print("\n10. Date Range")

print("First visit:", demo["VISDATE"].min())
print("Last visit:", demo["VISDATE"].max())

print(
    "Missing visit dates:",
    demo["VISDATE"].isna().sum()
)

# --------------------------------------------------
# 17. Validate participant RID 7092
# --------------------------------------------------

print("\n11. Participant 7092 Validation")

participant_7092 = demo.loc[
    demo["RID"] == 7092
]

if not participant_7092.empty:

    print(
        participant_7092.to_string(index=False)
    )

else:

    print("Participant 7092 not found.")

# --------------------------------------------------
# 18. Final missing values
# --------------------------------------------------

print("\n12. Final Missing Values")

print(demo.isna().sum())

# --------------------------------------------------
# 19. Save prepared dataset
# --------------------------------------------------

demo.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 60)
print("Visit-Level Demographic Preparation Completed!")
print("=" * 60)

print("\nFinal Dataset Saved Successfully!")

print("Output:", output_path)

print("\nOriginal demographic dataset was not modified.")

print("\nProcess finished successfully.")