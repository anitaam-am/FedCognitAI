from pathlib import Path
import pandas as pd

# Load datasets
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

dx = pd.read_csv(
    data_folder / "DXSUM_30Nov2026.csv",
    low_memory=False
)

mmse = pd.read_csv(
    data_folder / "MMSE_02Dec2026.csv",
    low_memory=False
)

print("FedCognitAI - MMSE Analysis")

# Define matching keys
key_columns = ["PHASE", "RID", "VISCODE"]

# Check duplicate records
print("\n1. Duplicate Records")

print(
    "DXSUM:",
    dx.duplicated(subset=key_columns).sum()
)

print(
    "MMSE:",
    mmse.duplicated(subset=key_columns).sum()
)

# Prepare unique visit records
dx_keys = dx[key_columns].dropna().drop_duplicates()

mmse_keys = mmse[key_columns].dropna().drop_duplicates()

# Match records
matched = dx_keys.merge(
    mmse_keys,
    on=key_columns,
    how="left",
    indicator=True
)

print("\n2. Visit Matching")

print("Total DXSUM visits:", len(dx_keys))

print(
    "Visits with MMSE:",
    (matched["_merge"] == "both").sum()
)

print(
    "Visits without MMSE:",
    (matched["_merge"] == "left_only").sum()
)

# Check MMSE score availability
print("\n3. MMSE Score Availability")

print("Total MMSE records:", len(mmse))

print(
    "Available MMSCORE:",
    mmse["MMSCORE"].notna().sum()
)

print(
    "Missing MMSCORE:",
    mmse["MMSCORE"].isna().sum()
)

print("\nMMSE Analysis Completed!")
print("\n4. MMSCORE Availability in Matched Visits")

mmse_valid = mmse.loc[
    mmse["MMSCORE"].notna(),
    key_columns + ["MMSCORE"]
].copy()

matched_scores = dx_keys.merge(
    mmse_valid,
    on=key_columns,
    how="inner"
)

print(
    "Matched visits with valid MMSCORE:",
    len(matched_scores)
)

print(
    "Matched visits without valid MMSCORE:",
    len(dx_keys) - len(matched_scores)
)

print("\nMMSCORE Statistics:")

print(
    matched_scores["MMSCORE"].describe()
)

print("\nMMSCORE Availability Check Completed!")
print("\n5. Detailed MMSCORE Validation")

mmse["MMSCORE_NUM"] = pd.to_numeric(
    mmse["MMSCORE"],
    errors="coerce"
)

matched_mmse = dx_keys.merge(
    mmse[key_columns + ["MMSCORE_NUM"]],
    on=key_columns,
    how="left",
    indicator=True,
    validate="one_to_one"
)

matched_visits = matched_mmse[
    matched_mmse["_merge"] == "both"
]

print("\nMatched MMSE Records:")
print(len(matched_visits))

print(
    "Missing MMSCORE:",
    matched_visits["MMSCORE_NUM"].isna().sum()
)

print("\nNegative MMSCORE Values:")

print(
    matched_visits.loc[
        matched_visits["MMSCORE_NUM"] < 0,
        "MMSCORE_NUM"
    ].value_counts().sort_index()
)

print("\nScores Outside 0-30:")

invalid_scores = matched_visits[
    ~matched_visits["MMSCORE_NUM"].between(0, 30)
    & matched_visits["MMSCORE_NUM"].notna()
]

print("Invalid or special values:", len(invalid_scores))

valid_scores = matched_visits[
    matched_visits["MMSCORE_NUM"].between(0, 30)
]

print("\nScores Within 0-30:")
print("Count:", len(valid_scores))

print("\nValid Score Statistics:")
print(valid_scores["MMSCORE_NUM"].describe())

print("\nMMSCORE Validation Completed!")
print("\n6. Creating Clean MMSE Dataset")

# Create a copy of the original MMSE dataset
mmse_clean = mmse.copy()

# Convert MMSCORE to numeric
mmse_clean["MMSCORE"] = pd.to_numeric(
    mmse_clean["MMSCORE"],
    errors="coerce"
)

# Count scores outside the documented range
invalid_mask = ~mmse_clean["MMSCORE"].between(
    0, 30
) & mmse_clean["MMSCORE"].notna()

print(
    "Invalid scores in full MMSE dataset:",
    invalid_mask.sum()
)

print(
    "Missing scores:",
    mmse_clean["MMSCORE"].isna().sum()
)

# Preserve original values in a separate column
mmse_clean["MMSCORE_RAW"] = mmse_clean["MMSCORE"]

# Replace out-of-range values with missing values
mmse_clean.loc[
    invalid_mask,
    "MMSCORE"
] = float("nan")

print(
    "Remaining valid scores:",
    mmse_clean["MMSCORE"].between(0, 30).sum()
)

# Save cleaned dataset
output_folder = data_folder / "processed"
output_folder.mkdir(exist_ok=True)

output_path = output_folder / "mmse_clean.csv"

mmse_clean.to_csv(
    output_path,
    index=False
)

print("\nClean MMSE dataset saved successfully!")
print("Original MMSE file was not modified.")