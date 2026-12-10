from pathlib import Path
import pandas as pd

# Load ADNI datasets
project_folder = Path(__file__).resolve().parent
data_folder = project_folder / "data"

dx = pd.read_csv(
    data_folder / "DXSUM_30Nov2026.csv",
    low_memory=False
)

demo = pd.read_csv(
    data_folder / "All_Subjects_PTDEMOG_06Dec2026.csv",
    low_memory=False
)

mmse = pd.read_csv(
    data_folder / "MMSE_02Dec2026.csv",
    low_memory=False
)

print("FedCognitAI - Data Integration Analysis")

# Dataset dimensions
print("\n1. Dataset Dimensions")

print("DXSUM:", dx.shape)
print("PTDEMOG:", demo.shape)
print("MMSE:", mmse.shape)

# Check required columns
print("\n2. Check Required Columns")

key_columns = ["PHASE", "RID", "VISCODE"]

datasets = {
    "DXSUM": dx,
    "PTDEMOG": demo,
    "MMSE": mmse
}

for name, dataset in datasets.items():

    missing_columns = [
        col for col in key_columns
        if col not in dataset.columns
    ]

    if missing_columns:
        print(name, "Missing columns:", missing_columns)
    else:
        print(name, "All key columns are available.")

# Check duplicate records
print("\n3. Duplicate Records")

for name, dataset in datasets.items():

    duplicates = dataset.duplicated(
        subset=key_columns
    ).sum()

    print(name, ":", duplicates)

# Count unique participants
print("\n4. Unique Participants")

print("DXSUM:", dx["RID"].nunique())
print("PTDEMOG:", demo["RID"].nunique())
print("MMSE:", mmse["RID"].nunique())

# Match datasets using common keys
print("\n5. Matching by PHASE, RID and VISCODE")

dx_keys = (
    dx[key_columns]
    .dropna()
    .drop_duplicates()
)

demo_keys = (
    demo[key_columns]
    .dropna()
    .drop_duplicates()
)

mmse_keys = (
    mmse[key_columns]
    .dropna()
    .drop_duplicates()
)

dx_demo_match = dx_keys.merge(
    demo_keys,
    on=key_columns,
    how="inner"
)

dx_mmse_match = dx_keys.merge(
    mmse_keys,
    on=key_columns,
    how="inner"
)

print("DXSUM and PTDEMOG:", len(dx_demo_match))
print("DXSUM and MMSE:", len(dx_mmse_match))

# Match participants using RID
print("\n6. Matching Participants by RID")

dx_rids = set(dx["RID"].dropna().unique())
demo_rids = set(demo["RID"].dropna().unique())

matched_rids = dx_rids.intersection(demo_rids)

print("DXSUM participants:", len(dx_rids))
print("PTDEMOG participants:", len(demo_rids))
print("Matched participants:", len(matched_rids))
print("Unmatched DXSUM participants:", len(dx_rids - demo_rids))

# Define demographic columns
print("\n7. Demographic Consistency")

demographic_columns = [
    "PTGENDER",
    "PTEDUCAT",
    "PTDOB",
    "PTDOBYY"
]

for column in demographic_columns:

    if column not in demo.columns:
        print(column, ": Column not found")
        continue

    distinct_values = demo.groupby(
        "RID"
    )[column].nunique(dropna=True)

    conflicts = distinct_values[distinct_values > 1]

    print(
        column,
        "- Conflicting participants:",
        len(conflicts)
    )

# Inspect demographic conflicts
print("\n8. Inspect Demographic Conflicts")

for column in demographic_columns:

    if column not in demo.columns:
        continue

    distinct_values = demo.groupby(
        "RID"
    )[column].nunique(dropna=True)

    conflict_rids = distinct_values[
        distinct_values > 1
    ].index.tolist()

    distinct_by_phase = demo.groupby(
        ["PHASE", "RID"]
    )[column].nunique(dropna=True)

    phase_conflicts = distinct_by_phase[
        distinct_by_phase > 1
    ]

    print("\nVariable:", column)
    print("Conflicting participants:", len(conflict_rids))
    print("Conflicts within PHASE and RID:", len(phase_conflicts))

    if conflict_rids:

        sample_rids = conflict_rids[:3]

        sample = demo.loc[
            demo["RID"].isin(sample_rids),
            ["PHASE", "RID", "VISCODE", column]
        ]

        print("\nSample conflicting records:")

        print(
            sample.sort_values(
                ["RID", "PHASE", "VISCODE"]
            ).to_string(index=False)
        )

# Recheck demographics after handling missing codes
print("\n9. Rechecking Demographics")

demo_check = demo.copy()

for column in demographic_columns:

    if column not in demo_check.columns:
        continue

    if column in ["PTGENDER", "PTEDUCAT"]:

        numeric_values = pd.to_numeric(
            demo_check[column],
            errors="coerce"
        )

        demo_check[column] = numeric_values.mask(
            numeric_values.isin([-4, -1])
        )

    else:

        text_values = (
            demo_check[column]
            .astype("string")
            .str.strip()
        )

        demo_check[column] = demo_check[column].mask(
            text_values.isin([
                "-4",
                "-4.0",
                "-1",
                "-1.0"
            ])
        )

    distinct_by_rid = demo_check.groupby(
        "RID"
    )[column].nunique(dropna=True)

    distinct_by_phase = demo_check.groupby(
        ["PHASE", "RID"]
    )[column].nunique(dropna=True)

    conflicts = distinct_by_rid[
        distinct_by_rid > 1
    ]

    phase_conflicts = distinct_by_phase[
        distinct_by_phase > 1
    ]

    print("\nVariable:", column)
    print("Conflicting participants:", len(conflicts))
    print("Conflicts within phase:", len(phase_conflicts))

    if len(conflicts) > 0:

        sample_rids = conflicts.index[:3]

        sample = demo_check.loc[
            demo_check["RID"].isin(sample_rids),
            ["PHASE", "RID", "VISCODE", column]
        ]

        print("\nRemaining conflicting records:")

        print(
            sample.sort_values(
                ["RID", "PHASE", "VISCODE"]
            ).to_string(index=False)
        )

print("\nData Integration Analysis Completed!")
print("Original datasets were not modified.")
print("\n10. Inspect Within-Phase Education Conflicts")

education = pd.to_numeric(
    demo["PTEDUCAT"],
    errors="coerce"
)

education = education.mask(
    education.isin([-4, -1])
)

education_data = demo.assign(
    PTEDUCAT_CLEAN=education
)

education_counts = education_data.groupby(
    ["PHASE", "RID"]
)["PTEDUCAT_CLEAN"].nunique(dropna=True)

conflicts = education_counts[
    education_counts > 1
]

print("Number of conflicting groups:", len(conflicts))

for phase, rid in conflicts.index:

    columns = [
        col for col in [
            "PHASE",
            "RID",
            "VISCODE",
            "EXAMDATE",
            "PTEDUCAT"
        ]
        if col in demo.columns
    ]

    records = education_data.loc[
        (education_data["PHASE"] == phase) &
        (education_data["RID"] == rid),
        columns
    ]

    print("\nPHASE:", phase, "| RID:", rid)
    print(records.to_string(index=False))
print("\n11. Checking Actual Visit Dates")

rid = 7092

participant_records = demo.loc[
    demo["RID"] == rid,
    ["PHASE", "RID", "VISCODE", "VISDATE", "PTEDUCAT"]
].copy()

participant_records["VISDATE"] = pd.to_datetime(
    participant_records["VISDATE"],
    errors="coerce"
)

participant_records = participant_records.sort_values(
    "VISDATE"
)

print(participant_records.to_string(index=False))