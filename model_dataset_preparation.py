from pathlib import Path
import pandas as pd

# Load merged dataset
project_folder = Path(__file__).resolve().parent
processed_folder = project_folder / "data" / "processed"

df = pd.read_csv(
    processed_folder / "merged_dataset.csv",
    low_memory=False
)

print("FedCognitAI - Model Dataset Preparation")

# Check dataset dimensions
print("\n1. Original Dataset")
print("Shape:", df.shape)

# Create target column
df["TARGET"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="string"
)

df.loc[df["DIAGNOSIS"] == 1, "TARGET"] = "CN"
df.loc[df["DIAGNOSIS"] == 2, "TARGET"] = "MCI"

# Identify Alzheimer's dementia in ADNI1
adni1_ad = (
    (df["PHASE"] == "ADNI1") &
    (df["DIAGNOSIS"] == 3) &
    (df["DXAD"] == 1)
)

# Identify Alzheimer's dementia in later phases
later_ad = (
    df["PHASE"].isin(
        ["ADNIGO", "ADNI2", "ADNI3", "ADNI4"]
    ) &
    (df["DIAGNOSIS"] == 3) &
    (df["DXDDUE"] == 1)
)

df.loc[adni1_ad | later_ad, "TARGET"] = "AD"

# Display target distribution
print("\n2. Target Distribution")
print(df["TARGET"].value_counts(dropna=False))

# Keep records with valid target labels
model_data = df.loc[
    df["TARGET"].notna()
].copy()

# Convert examination date
exam_date = pd.to_datetime(
    model_data["EXAMDATE"],
    errors="coerce",
    format="mixed"
)

# Extract birth year
birth_date = pd.to_datetime(
    model_data["PTDOBYY"],
    errors="coerce",
    format="mixed"
)

# Calculate approximate age at examination
model_data["AGE"] = (
    exam_date.dt.year - birth_date.dt.year
)

# Select model features
feature_columns = [
    "AGE",
    "PTGENDER",
    "PTEDUCAT",
    "MMSCORE"
]

selected_columns = [
    "RID"
] + feature_columns + ["TARGET"]

model_data = model_data[
    selected_columns
].copy()

# Check selected dataset
print("\n3. Selected Dataset")
print("Shape:", model_data.shape)

print("\n4. Selected Columns")
print(model_data.columns.tolist())

print("\n5. Missing Values")
print(model_data.isna().sum())

print("\n6. Feature Statistics")
print(model_data[feature_columns].describe())

print("\n7. Unique Participants")
print(model_data["RID"].nunique())

print("\n8. Final Target Distribution")
print(model_data["TARGET"].value_counts())

print("\nModel Dataset Analysis Completed!")
# Check missing values by target class
print("\n9. Missing Values by Target")

missing_by_target = (
    model_data.groupby("TARGET")[feature_columns]
    .agg(lambda x: x.isna().sum())
)

print(missing_by_target)

# Select records with valid MMSE scores
complete_mmse = model_data.loc[
    model_data["MMSCORE"].between(0, 30)
].copy()

print("\n10. Dataset with Valid MMSE Scores")

print("Shape:", complete_mmse.shape)

print("\nTarget Distribution:")
print(complete_mmse["TARGET"].value_counts())

print("\nUnique Participants:")
print(complete_mmse["RID"].nunique())

print("\nRemaining Missing Values:")
print(complete_mmse.isna().sum())
# Check temporal consistency
print("\n11. Checking MMSE Visit Dates")

date_check = df.loc[
    df["TARGET"].notna()
    & df["MMSCORE"].between(0, 30)
].copy()

date_check["DX_DATE"] = pd.to_datetime(
    date_check["EXAMDATE"],
    errors="coerce",
    format="mixed"
)

date_check["MMSE_DATE"] = pd.to_datetime(
    date_check["VISDATE"],
    errors="coerce",
    format="mixed"
)

date_check["DATE_DIFFERENCE"] = (
    date_check["MMSE_DATE"]
    - date_check["DX_DATE"]
).dt.days

print("\nDate Difference Statistics:")
print(date_check["DATE_DIFFERENCE"].describe())

print("\nSame-day assessments:")
print((date_check["DATE_DIFFERENCE"] == 0).sum())

print("\nDifferences greater than 30 days:")
print((date_check["DATE_DIFFERENCE"].abs() > 30).sum())

print("\nMissing date differences:")
print(date_check["DATE_DIFFERENCE"].isna().sum())

print("\nDate Validation Completed!")
print("\n12. Inspecting Large Date Differences")

date_check["ABS_DATE_DIFFERENCE"] = (
    date_check["DATE_DIFFERENCE"].abs()
)

print("\nDate Difference Direction")

print(
    "MMSE before diagnosis:",
    (date_check["DATE_DIFFERENCE"] < 0).sum()
)

print(
    "Same day:",
    (date_check["DATE_DIFFERENCE"] == 0).sum()
)

print(
    "MMSE after diagnosis:",
    (date_check["DATE_DIFFERENCE"] > 0).sum()
)

print("\nLargest 20 Date Differences")

columns_to_show = [
    "PHASE",
    "RID",
    "VISCODE",
    "EXAMDATE",
    "VISDATE",
    "DATE_DIFFERENCE",
    "DIAGNOSIS",
    "TARGET",
    "MMSCORE"
]

print(
    date_check.sort_values(
        "ABS_DATE_DIFFERENCE",
        ascending=False
    )[columns_to_show].head(20).to_string(index=False)
)

print("\nDate Difference Summary by Phase")

print(
    date_check.groupby("PHASE")["DATE_DIFFERENCE"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nDate Inspection Completed!")
# Apply temporal eligibility criteria
print("\n13. Temporal Filtering")

temporal_mask = date_check["DATE_DIFFERENCE"].between(
    -30, 0
)

temporal_data = date_check.loc[
    temporal_mask
].copy()

print("Records before filtering:", len(date_check))

print("Records after filtering:", len(temporal_data))

print(
    "Excluded records:",
    len(date_check) - len(temporal_data)
)

print("\nTarget Distribution:")
print(temporal_data["TARGET"].value_counts())

print("\nUnique Participants:")
print(temporal_data["RID"].nunique())
birth_date = pd.to_datetime(
    temporal_data["PTDOBYY"],
    errors="coerce",
    format="mixed"
)

temporal_data["AGE"] = (
    temporal_data["DX_DATE"].dt.year
    - birth_date.dt.year
)
print("\nMissing Feature Values:")
print(temporal_data[feature_columns].isna().sum())

print("\nTemporal Filtering Completed!")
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