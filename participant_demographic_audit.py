from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Participant Demographic Audit")
print("=" * 60)


def main():

    project_folder = Path(__file__).resolve().parent
    processed_folder = project_folder / "data" / "processed"

    input_path = processed_folder / "demographic_visits.csv"

    output_rid = (
        processed_folder / "demographic_conflicts_by_RID.csv"
    )

    output_phase = (
        processed_folder / "demographic_conflicts_by_RID_PHASE.csv"
    )

    print("\n1. Loading Demographic Dataset")

    demo = pd.read_csv(input_path, low_memory=False)

    print("Dataset shape:", demo.shape)

    demographic_columns = [
        "PTGENDER",
        "PTEDUCAT",
        "PTDOB",
        "PTDOBYY"
    ]

    required_columns = [
        "RID",
        "PHASE",
        "VISCODE",
        "VISDATE"
    ] + demographic_columns

    missing_columns = [
        col for col in required_columns
        if col not in demo.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("\n2. Standardizing RID")

    demo["RID"] = pd.to_numeric(
        demo["RID"],
        errors="coerce"
    ).astype("Int64")

    if demo["RID"].isna().any():
        raise ValueError("Missing RID values found.")

    print("RID standardized successfully.")

    print("\n3. Participant Overview")

    print("Total records:", len(demo))
    print("Unique participants:", demo["RID"].nunique())
    print("Unique phases:", demo["PHASE"].nunique())

    # --------------------------------------------------
    # 4. Audit demographic conflicts
    # --------------------------------------------------

    def create_conflict_report(group_columns, level):

        results = []

        for key, group in demo.groupby(
            group_columns,
            dropna=False
        ):

            if not isinstance(key, tuple):
                key = (key,)

            identifiers = dict(
                zip(group_columns, key)
            )

            for column in demographic_columns:

                values = sorted(
                    group[column]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if len(values) > 1:

                    results.append({
                        "LEVEL": level,
                        **identifiers,
                        "VARIABLE": column,
                        "UNIQUE_VALUES": len(values),
                        "VALUES": " | ".join(values),
                        "RECORDS": len(group)
                    })

        return pd.DataFrame(results)

    # --------------------------------------------------
    # 5. Conflicts across all phases
    # --------------------------------------------------

    print("\n4. Checking Conflicts by RID")

    rid_conflicts = create_conflict_report(
        ["RID"],
        "Participant"
    )

    print(
        "Participant-level conflicts:",
        len(rid_conflicts)
    )

    if not rid_conflicts.empty:

        print("\nConflicts by variable:")

        print(
            rid_conflicts.groupby("VARIABLE").size()
        )

        print("\nSample conflicts:")

        print(
            rid_conflicts.head(30).to_string(index=False)
        )

    # --------------------------------------------------
    # 6. Conflicts within each phase
    # --------------------------------------------------

    print("\n5. Checking Conflicts by RID and PHASE")

    phase_conflicts = create_conflict_report(
        ["RID", "PHASE"],
        "Participant-Phase"
    )

    print(
        "Participant-phase conflicts:",
        len(phase_conflicts)
    )

    if not phase_conflicts.empty:

        print("\nConflicts by variable:")

        print(
            phase_conflicts.groupby("VARIABLE").size()
        )

        print("\nSample conflicts:")

        print(
            phase_conflicts.head(30).to_string(index=False)
        )

    # --------------------------------------------------
    # 7. Save audit reports
    # --------------------------------------------------

    print("\n6. Saving Audit Reports")

    rid_conflicts.to_csv(
        output_rid,
        index=False
    )

    phase_conflicts.to_csv(
        output_phase,
        index=False
    )

    print("Participant-level report:", output_rid)

    print("Participant-phase report:", output_phase)

    print("\nOriginal demographic dataset was not modified.")

    print("=" * 60)
    print("Demographic Audit Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()