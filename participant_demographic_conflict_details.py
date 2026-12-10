from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Demographic Conflict Details")
print("=" * 60)


def main():

    project_folder = Path(__file__).resolve().parent

    processed_folder = (
        project_folder / "data" / "processed"
    )

    demo_path = (
        processed_folder / "demographic_visits.csv"
    )

    conflicts_path = (
        processed_folder / "demographic_conflicts_by_RID.csv"
    )

    phase_conflicts_path = (
        processed_folder
        / "demographic_conflicts_by_RID_PHASE.csv"
    )

    output_path = (
        processed_folder
        / "demographic_conflict_records.csv"
    )

    phase_output_path = (
        processed_folder
        / "demographic_phase_conflict_records.csv"
    )

    # 1. Load files

    print("\n1. Loading Files")

    demo = pd.read_csv(
        demo_path,
        low_memory=False
    )

    conflicts = pd.read_csv(
        conflicts_path
    )

    phase_conflicts = pd.read_csv(
        phase_conflicts_path
    )

    demo["RID"] = pd.to_numeric(
        demo["RID"],
        errors="coerce"
    ).astype("Int64")

    conflicts["RID"] = pd.to_numeric(
        conflicts["RID"],
        errors="coerce"
    ).astype("Int64")

    phase_conflicts["RID"] = pd.to_numeric(
        phase_conflicts["RID"],
        errors="coerce"
    ).astype("Int64")

    # 2. Identify participants with conflicts

    print("\n2. Identifying Conflicted Participants")

    conflict_rids = (
        conflicts["RID"]
        .dropna()
        .unique()
    )

    print(
        "Unique participants with conflicts:",
        len(conflict_rids)
    )

    # 3. Extract all records of conflicted participants

    print("\n3. Extracting Participant Records")

    conflict_records = demo.loc[
        demo["RID"].isin(conflict_rids)
    ].copy()

    conflict_records["_SORT_DATE"] = pd.to_datetime(
        conflict_records["VISDATE"],
        errors="coerce",
        format="mixed"
    )

    conflict_records = conflict_records.sort_values(
        ["RID", "PHASE", "_SORT_DATE", "VISCODE"],
        na_position="last"
    )

    conflict_records = conflict_records.drop(
        columns=["_SORT_DATE"]
    )

    print(
        "Total records extracted:",
        len(conflict_records)
    )

    # 4. Extract records with within-phase conflicts

    print("\n4. Extracting Phase-Level Conflicts")

    phase_keys = (
        phase_conflicts[["RID", "PHASE"]]
        .drop_duplicates()
    )

    phase_records = demo.merge(
        phase_keys,
        on=["RID", "PHASE"],
        how="inner"
    )

    phase_records["_SORT_DATE"] = pd.to_datetime(
        phase_records["VISDATE"],
        errors="coerce",
        format="mixed"
    )

    phase_records = phase_records.sort_values(
        ["RID", "PHASE", "_SORT_DATE", "VISCODE"],
        na_position="last"
    )

    phase_records = phase_records.drop(
        columns=["_SORT_DATE"]
    )

    print(
        "Phase-level conflict records:",
        len(phase_records)
    )

    # 5. Save reports

    print("\n5. Saving Detailed Reports")

    conflict_records.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    phase_records.to_csv(
        phase_output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("Participant report:", output_path)

    print("Phase report:", phase_output_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Conflict Detail Extraction Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()