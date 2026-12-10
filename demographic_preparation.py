from pathlib import Path
import pandas as pd

# Load PTDEMOG dataset
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

demo = pd.read_csv(
    data_folder / "All_Subjects_PTDEMOG_06Dec2026.csv",
    low_memory=False
)

print("FedCognitAI - Demographic Data Preparation")

# Select demographic columns
demographic_columns = [
    "PTGENDER",
    "PTEDUCAT",
    "PTDOB",
    "PTDOBYY"
]

# Check required columns
required_columns = [
    "RID",
    "VISDATE"
] + demographic_columns

missing_columns = [
    column for column in required_columns
    if column not in demo.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Convert visit dates
demo["VISDATE"] = pd.to_datetime(
    demo["VISDATE"],
    errors="coerce"
)

# Convert numeric demographic variables
for column in ["PTGENDER", "PTEDUCAT"]:

    demo[column] = pd.to_numeric(
        demo[column],
        errors="coerce"
    )

    demo[column] = demo[column].mask(
        demo[column].isin([-4, -1])
    )

# Handle missing codes in date-related variables
for column in ["PTDOB", "PTDOBYY"]:

    demo[column] = (
        demo[column]
        .astype("string")
        .str.strip()
    )

    demo[column] = demo[column].replace(
        ["", "-4", "-4.0", "-1", "-1.0"],
        pd.NA
    )

# Sort records by participant and actual visit date
demo_sorted = demo.sort_values(
    ["RID", "VISDATE"],
    ascending=True,
    na_position="last"
)

# Keep the earliest valid value for each participant
demographic_data = (
    demo_sorted
    .groupby("RID")[demographic_columns]
    .first()
    .reset_index()
)

# Check the prepared dataset
print("\nOriginal PTDEMOG shape:", demo.shape)

print(
    "Prepared demographic shape:",
    demographic_data.shape
)

print(
    "Unique participants:",
    demographic_data["RID"].nunique()
)

print(
    "Duplicate RIDs:",
    demographic_data["RID"].duplicated().sum()
)

print("\nMissing values:")
print(demographic_data.isna().sum())

# Create output folder
output_folder = data_folder / "processed"
output_folder.mkdir(exist_ok=True)

# Save prepared demographic dataset
output_path = (
    output_folder / "demographic_clean.csv"
)

demographic_data.to_csv(
    output_path,
    index=False
)

print("\nDemographic preparation completed!")
print("Saved to:", output_path)
# Validate prepared demographic dataset

print("\nValidation of Prepared Dataset")

# Check participant RID 7092
print("\nParticipant RID 7092:")

print(
    demographic_data.loc[
        demographic_data["RID"] == 7092
    ].to_string(index=False)
)

# Load DXSUM dataset
dx = pd.read_csv(
    data_folder / "DXSUM_30Nov2026.csv",
    low_memory=False
)

# Compare participant coverage
dx_rids = dx[["RID"]].drop_duplicates()

coverage = dx_rids.merge(
    demographic_data[["RID"]],
    on="RID",
    how="left",
    indicator=True
)

print("\nParticipant Coverage:")

print(
    coverage["_merge"].value_counts()
)

print("\nValidation Completed!")
print("\nChecking Unmatched Participants")

dx_rids_set = set(dx["RID"].dropna().unique())

demo_rids_set = set(
    demographic_data["RID"].dropna().unique()
)

unmatched_rids = sorted(
    dx_rids_set - demo_rids_set
)

print("Unmatched RIDs:", unmatched_rids)

for rid in unmatched_rids:

    records = dx.loc[
        dx["RID"] == rid,
        ["PHASE", "RID", "VISCODE", "EXAMDATE", "DIAGNOSIS"]
    ]

    print("\nUnmatched Participant Records:")
    print(records.to_string(index=False))

print("\nUnmatched Participant Check Completed!")
print("\nChecking RID 5291 in MMSE")

mmse = pd.read_csv(
    data_folder / "MMSE_02Dec2026.csv",
    low_memory=False
)

rid = 5291

mmse_record = mmse.loc[
    mmse["RID"] == rid
].copy()

print("MMSE records found:", len(mmse_record))

if not mmse_record.empty:
    print("\nMMSE Participant Records:")
    print(mmse_record.to_string(index=False))
else:
    print("No MMSE records found for RID 5291.")

print("\nMMSE Check Completed!")