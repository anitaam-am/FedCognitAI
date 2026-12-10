from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Missing Demographic Investigation")
print("=" * 60)

def main():

    project_folder = Path(__file__).resolve().parent

    data_folder = project_folder / "data"
    processed_folder = data_folder / "processed"

    # Load original datasets

    demo = pd.read_csv(
        processed_folder / "demographic_visits.csv",
        low_memory=False
    )

    dxsum = pd.read_csv(
        data_folder / "DXSUM_30Nov2026.csv",
        low_memory=False
    )

    mmse = pd.read_csv(
        processed_folder / "mmse_clean.csv",
        low_memory=False
    )

    # Standardize RID

    for df in [demo, dxsum, mmse]:

        df["RID"] = pd.to_numeric(
            df["RID"],
            errors="coerce"
        ).astype("Int64")

    # Participants requiring investigation

    target_rids = [5291, 10171, 10874, 6865, 6014]

    datasets = [
        ("DEMOGRAPHIC DATA", demo, [
            "PHASE", "RID", "VISCODE", "VISDATE",
            "PTGENDER", "PTDOB", "PTDOBYY", "PTEDUCAT"
        ]),

        ("DXSUM DATA", dxsum, [
            "PHASE", "RID", "VISCODE", "EXAMDATE",
            "DIAGNOSIS"
        ]),

        ("MMSE DATA", mmse, [
            "PHASE", "RID", "VISCODE", "VISDATE",
            "MMSCORE"
        ])
    ]

    # Inspect each participant

    for rid in target_rids:

        print("\n" + "=" * 60)
        print(f"PARTICIPANT RID: {rid}")
        print("=" * 60)

        for name, df, columns in datasets:

            print(f"\n{name}")

            available_columns = [
                col for col in columns
                if col in df.columns
            ]

            records = df.loc[
                df["RID"] == rid,
                available_columns
            ]

            if records.empty:

                print("No records found.")

            else:

                print(
                    records.to_string(index=False)
                )

    print("\nInvestigation Completed!")


if __name__ == "__main__":
    main()