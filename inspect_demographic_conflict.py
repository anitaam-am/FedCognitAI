from pathlib import Path
import pandas as pd

project_folder = Path(__file__).resolve().parent
processed_folder = project_folder / "data" / "processed"

demo = pd.read_csv(
    processed_folder / "demographic_visits.csv"
)

exceptions = pd.read_csv(
    processed_folder / "participant_demographic_exceptions.csv"
)

# Find participants with conflicting birth years

conflicts = exceptions.loc[
    exceptions["VARIABLE"] == "PTDOBYY"
]

print("PTDOBYY Conflicts:")
print(conflicts.to_string(index=False))

# Inspect original records

for rid in conflicts["RID"]:

    print(f"\nOriginal records for RID {rid}:")

    participant = demo.loc[
        demo["RID"] == rid,
        [
            "PHASE",
            "RID",
            "VISCODE",
            "VISDATE",
            "PTDOBYY",
            "PTDOB"
        ]
    ]

    print(
        participant.to_string(index=False)
    )