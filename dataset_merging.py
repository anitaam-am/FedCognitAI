from pathlib import Path
import pandas as pd

print("=" * 60)
print("FedCognitAI - Dataset Merging")
print("=" * 60)


def main():

    # --------------------------------------------------
    # 1. Set project paths
    # --------------------------------------------------

    project_folder = Path(__file__).resolve().parent
    data_folder = project_folder / "data"
    processed_folder = data_folder / "processed"

    dxsum_path = data_folder / "DXSUM_30Nov2026.csv"
    demo_path = processed_folder / "demographic_visits.csv"
    mmse_path = processed_folder / "mmse_clean.csv"

    output_path = processed_folder / "merged_dataset.csv"

    processed_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 2. Load datasets
    # --------------------------------------------------

    print("\n1. Loading Datasets")

    dxsum = pd.read_csv(
        dxsum_path,
        low_memory=False
    )

    demo = pd.read_csv(
        demo_path,
        low_memory=False
    )

    mmse = pd.read_csv(
        mmse_path,
        low_memory=False
    )

    print("DXSUM:", dxsum.shape)
    print("Demographics:", demo.shape)
    print("MMSE:", mmse.shape)

    # --------------------------------------------------
    # 3. Check required columns
    # --------------------------------------------------

    print("\n2. Checking Required Columns")

    visit_keys = ["PHASE", "RID", "VISCODE"]

    for name, data in [
        ("DXSUM", dxsum),
        ("Demographics", demo),
        ("MMSE", mmse)
    ]:
        missing_columns = [
            col for col in visit_keys
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{name} is missing columns: {missing_columns}"
            )

    print("All required columns are available.")

    print("\n3. Standardizing Merge Keys")

    for data in [dxsum, demo, mmse]:

        data["PHASE"] = (
            data["PHASE"].astype("string").str.strip()
        )

        data["VISCODE"] = (
            data["VISCODE"].astype("string").str.strip()
        )

        data["RID"] = pd.to_numeric(
            data["RID"], errors="coerce"
        ).astype("Int64")

        if data[visit_keys].isna().any().any():
            raise ValueError("Missing merge keys found.")

    print("Merge keys standardized successfully.")

    # --------------------------------------------------

    print("\n5. Checking Duplicate Visit Keys")

    def check_duplicates(frame, name):

        duplicate_mask = frame.duplicated(
            subset=visit_keys,
            keep=False
        )

        duplicate_count = duplicate_mask.sum()

        print(
            name,
            "Duplicate visit key rows:",
            duplicate_count
        )

        if duplicate_count > 0:

            report_path = (
                processed_folder
                / f"{name.lower()}_duplicate_keys.csv"
            )

            frame.loc[duplicate_mask].to_csv(
                report_path,
                index=False
            )

            print(
                "Duplicate records saved to:",
                report_path
            )

            return False

        return True

    dx_unique = check_duplicates(
        dxsum,
        "DXSUM"
    )

    demo_unique = check_duplicates(
        demo,
        "Demographics"
    )

    mmse_unique = check_duplicates(
        mmse,
        "MMSE"
    )

    if not all([
        dx_unique,
        demo_unique,
        mmse_unique
    ]):

        print("\nMerging stopped.")
        print("Duplicate visit keys require inspection.")

        return

    print("All visit keys are unique.")

    # --------------------------------------------------
    # 7. Prepare demographic dataset
    # --------------------------------------------------

    print("\n6. Preparing Visit-Level Demographics")

    demo_for_merge = demo.copy()

    # Keep demographic visit date separate
    # from the MMSE visit date

    demo_for_merge = demo_for_merge.rename(
        columns={
            "VISDATE": "DEMOGRAPHIC_VISDATE"
        }
    )
    # --------------------------------------------------
    # Investigate Unmatched Visit Keys
    # --------------------------------------------------

    print("\nInvestigating Unmatched Visit Keys")

    dx_keys = dxsum[visit_keys].drop_duplicates()

    demo_keys = demo_for_merge[
        visit_keys
    ].drop_duplicates()

    # DXSUM visits without demographic matches

    dx_unmatched = dx_keys.merge(
        demo_keys,
        on=visit_keys,
        how="left",
        indicator=True
    )

    dx_unmatched = dx_unmatched.loc[
        dx_unmatched["_merge"] == "left_only"
    ].drop(columns="_merge")

    # Demographic visits without DXSUM matches

    demo_unmatched = demo_keys.merge(
        dx_keys,
        on=visit_keys,
        how="left",
        indicator=True
    )

    demo_unmatched = demo_unmatched.loc[
        demo_unmatched["_merge"] == "left_only"
        ].drop(columns="_merge")

    print("\nDXSUM unmatched visits:")
    print(len(dx_unmatched))

    print("\nDemographic unmatched visits:")
    print(len(demo_unmatched))

    print("\nDXSUM unmatched visits by PHASE:")
    print(dx_unmatched.groupby("PHASE").size())

    print("\nDemographic unmatched visits by PHASE:")
    print(demo_unmatched.groupby("PHASE").size())

    print("\nSample DXSUM unmatched records:")
    print(dx_unmatched.head(20).to_string(index=False))

    print("\nSample Demographic unmatched records:")
    print(demo_unmatched.head(20).to_string(index=False))
    # --------------------------------------------------
    # Analyze VISCODE Mismatches
    # --------------------------------------------------

    print("\nAnalyzing VISCODE Mismatches")

    # Compare participant and phase availability

    demo_phase_rid = demo_for_merge[
        ["PHASE", "RID"]
    ].drop_duplicates()

    dx_phase_rid = dxsum[
        ["PHASE", "RID"]
    ].drop_duplicates()

    phase_rid_check = dx_phase_rid.merge(
        demo_phase_rid,
        on=["PHASE", "RID"],
        how="left",
        indicator=True
    )

    print("\nParticipant-Phase Matching:")
    print(phase_rid_check["_merge"].value_counts())

    print("\nParticipant-Phase Matching by Phase:")
    print(
        phase_rid_check.groupby(
            ["PHASE", "_merge"]
        ).size()
    )

    # Identify unmatched visits with existing participants

    unmatched_existing_participants = (
        dx_unmatched.merge(
            demo_phase_rid,
            on=["PHASE", "RID"],
            how="inner"
        )
    )

    print(
        "\nUnmatched DXSUM visits with existing "
        "demographic participants:"
    )

    print(len(unmatched_existing_participants))

    # Inspect selected participants

    sample_rids = [2, 3, 7092]

    print("\nDXSUM Records for Selected Participants:")

    print(
        dxsum.loc[
            dxsum["RID"].isin(sample_rids),
            ["PHASE", "RID", "VISCODE", "EXAMDATE"]
        ].sort_values(
            ["RID", "PHASE", "EXAMDATE"]
        ).to_string(index=False)
    )

    print("\nDemographic Records for Selected Participants:")

    print(
        demo_for_merge.loc[
            demo_for_merge["RID"].isin(sample_rids),
            [
                "PHASE",
                "RID",
                "VISCODE",
                "DEMOGRAPHIC_VISDATE",
                "PTGENDER",
                "PTEDUCAT"
            ]
        ].sort_values(
            ["RID", "PHASE", "DEMOGRAPHIC_VISDATE"]
        ).to_string(index=False)
    )

    print("\nVISCODE Mismatch Analysis Completed!")
    print(
        "Demographic records:",
        len(demo_for_merge)
    )

    print(
        "Unique demographic participants:",
        demo_for_merge["RID"].nunique()
    )

    # --------------------------------------------------
    # 8. Merge demographic data
    # --------------------------------------------------

    print("\n7. Merging Demographic Data")

    merged = dxsum.merge(
        demo_for_merge,
        on=visit_keys,
        how="left",
        validate="one_to_one",
        indicator="_DEMO_MATCH"
    )

    demo_matched = (
        merged["_DEMO_MATCH"] == "both"
    ).sum()

    demo_unmatched = (
        merged["_DEMO_MATCH"] == "left_only"
    ).sum()

    print(
        "Demographic matched visits:",
        demo_matched
    )

    print(
        "Demographic unmatched visits:",
        demo_unmatched
    )
    # --------------------------------------------------
    # Check Date Consistency in Matched Visits
    # --------------------------------------------------

    print("\nChecking Date Consistency in Matched Visits")

    matched_demo = merged.loc[
        merged["_DEMO_MATCH"] == "both"
    ].copy()
    # Temporarily add MMSE visit dates for comparison

    mmse_dates = mmse[
        visit_keys + ["VISDATE"]
        ].rename(
        columns={
            "VISDATE": "MMSE_VISDATE"
        }
    )

    matched_demo = matched_demo.merge(
        mmse_dates,
        on=visit_keys,
        how="left",
        validate="one_to_one"
    )

    matched_demo["EXAMDATE_DT"] = pd.to_datetime(
        matched_demo["EXAMDATE"],
        errors="coerce",
        format="mixed"
    )

    matched_demo["DEMO_DATE_DT"] = pd.to_datetime(
        matched_demo["DEMOGRAPHIC_VISDATE"],
        errors="coerce",
        format="mixed"
    )

    matched_demo["DATE_DIFF"] = (
            matched_demo["DEMO_DATE_DT"]
            - matched_demo["EXAMDATE_DT"]
    ).dt.days

    matched_demo["ABS_DATE_DIFF"] = (
        matched_demo["DATE_DIFF"].abs()
    )

    print("\nDate Difference Statistics:")
    print(matched_demo["DATE_DIFF"].describe())

    print("\nSame-day visits:")
    print((matched_demo["DATE_DIFF"] == 0).sum())

    print("\nDifferences within 7 days:")
    print((matched_demo["ABS_DATE_DIFF"] <= 7).sum())

    print("\nDifferences within 30 days:")
    print((matched_demo["ABS_DATE_DIFF"] <= 30).sum())

    print("\nDifferences greater than 30 days:")
    print((matched_demo["ABS_DATE_DIFF"] > 30).sum())

    print("\nMissing date differences:")
    print(matched_demo["DATE_DIFF"].isna().sum())

    print("\nLargest 20 Date Differences:")

    columns_to_show = [
        "PHASE",
        "RID",
        "VISCODE",
        "EXAMDATE",
        "DEMOGRAPHIC_VISDATE",
        "DATE_DIFF"
    ]

    print(
        matched_demo.sort_values(
            "ABS_DATE_DIFF",
            ascending=False
        )[columns_to_show].head(20).to_string(index=False)
    )
    # --------------------------------------------------
    # Compare DXSUM, Demographics and MMSE Dates
    # --------------------------------------------------

    print("\nComparing All Three Visit Dates")

    matched_demo["MMSE_DATE_DT"] = pd.to_datetime(
        matched_demo["MMSE_VISDATE"],
        errors="coerce",
        format="mixed"
    )

    # MMSE date minus DXSUM date
    matched_demo["MMSE_DX_DIFF"] = (
            matched_demo["MMSE_DATE_DT"]
            - matched_demo["EXAMDATE_DT"]
    ).dt.days

    # MMSE date minus Demographic date
    matched_demo["MMSE_DEMO_DIFF"] = (
            matched_demo["MMSE_DATE_DT"]
            - matched_demo["DEMO_DATE_DT"]
    ).dt.days

    print("\nMMSE vs DXSUM Date Differences:")
    print(matched_demo["MMSE_DX_DIFF"].describe())

    print("\nMMSE vs Demographics Date Differences:")
    print(matched_demo["MMSE_DEMO_DIFF"].describe())

    print("\nInspecting Records with Demographic Date Differences > 30 Days")

    large_diff = matched_demo.loc[
        matched_demo["ABS_DATE_DIFF"] > 30
        ].copy()

    columns_to_show = [
        "PHASE",
        "RID",
        "VISCODE",
        "EXAMDATE",
        "DEMOGRAPHIC_VISDATE",
        "MMSE_VISDATE",
        "DATE_DIFF",
        "MMSE_DX_DIFF",
        "MMSE_DEMO_DIFF"
    ]

    print(
        large_diff.sort_values(
            "ABS_DATE_DIFF",
            ascending=False
        )[columns_to_show].head(30).to_string(index=False)
    )

    # Save all records with large date differences

    report_path = (
            processed_folder
            / "demographic_date_mismatches_over_30_days.csv"
    )

    large_diff.to_csv(
        report_path,
        index=False
    )

    print("\nLarge date difference records:", len(large_diff))
    print("Report saved to:", report_path)

    print("\nThree-Date Comparison Completed!")
    print("\nDate Consistency Check Completed!")
    merged = merged.drop(
        columns=["_DEMO_MATCH"]
    )

    # --------------------------------------------------
    # 9. Merge MMSE data
    # --------------------------------------------------

    print("\n8. Merging MMSE Data")

    merged = merged.merge(
        mmse,
        on=visit_keys,
        how="left",
        validate="one_to_one",
        indicator="_MMSE_MATCH",
        suffixes=("", "_MMSE")
    )

    mmse_matched = (
        merged["_MMSE_MATCH"] == "both"
    ).sum()

    mmse_unmatched = (
        merged["_MMSE_MATCH"] == "left_only"
    ).sum()

    print(
        "MMSE matched visits:",
        mmse_matched
    )

    print(
        "MMSE unmatched visits:",
        mmse_unmatched
    )

    merged = merged.drop(
        columns=["_MMSE_MATCH"]
    )

    # --------------------------------------------------
    # 10. Validate MMSE scores
    # --------------------------------------------------

    print("\n9. Checking MMSE Scores")

    merged["MMSCORE"] = pd.to_numeric(
        merged["MMSCORE"],
        errors="coerce"
    )

    valid_scores = merged["MMSCORE"].between(
        0,
        30
    )

    missing_scores = merged["MMSCORE"].isna()

    invalid_scores = (
        ~valid_scores
        & ~missing_scores
    )

    print(
        "Valid MMSE scores:",
        valid_scores.sum()
    )

    print(
        "Missing MMSE scores:",
        missing_scores.sum()
    )

    print(
        "Invalid or special MMSE scores:",
        invalid_scores.sum()
    )

    # --------------------------------------------------
    # 11. Validate demographic information
    # --------------------------------------------------

    print("\n10. Checking Demographic Values")

    for column in [
        "PTGENDER",
        "PTEDUCAT",
        "PTDOB",
        "PTDOBYY",
        "DEMOGRAPHIC_VISDATE"
    ]:

        if column in merged.columns:

            print(
                column,
                "Missing:",
                merged[column].isna().sum()
            )

    # --------------------------------------------------
    # 12. Final dataset validation
    # --------------------------------------------------

    print("\n11. Final Dataset Validation")

    print(
        "Original DXSUM shape:",
        dxsum.shape
    )

    print(
        "Final merged shape:",
        merged.shape
    )

    print(
        "Unique participants:",
        merged["RID"].nunique()
    )

    print(
        "Total visits:",
        len(merged)
    )

    final_duplicates = merged.duplicated(
        subset=visit_keys
    ).sum()

    print(
        "Duplicate visit keys in final dataset:",
        final_duplicates
    )

    rows_preserved = len(merged) == len(dxsum)

    print(
        "Original DXSUM rows preserved:",
        rows_preserved
    )

    # --------------------------------------------------
    # 13. Validate participant RID 7092
    # --------------------------------------------------

    print("\n12. Validating Participant RID 7092")

    participant = merged.loc[
        merged["RID"] == 7092
    ]

    if not participant.empty:

        columns_to_show = [
            "PHASE",
            "RID",
            "VISCODE",
            "EXAMDATE",
            "DEMOGRAPHIC_VISDATE",
            "VISDATE",
            "PTGENDER",
            "PTEDUCAT",
            "MMSCORE"
        ]

        available_columns = [
            col for col in columns_to_show
            if col in participant.columns
        ]

        print(
            participant[available_columns].to_string(
                index=False
            )
        )

    else:

        print("Participant RID 7092 not found.")

    # --------------------------------------------------
    # 14. Save merged dataset
    # --------------------------------------------------

    print("\n13. Saving Merged Dataset")

    merged.to_csv(
        output_path,
        index=False
    )

    print("Merged dataset saved successfully!")

    print("Output:", output_path)

    print("\nOriginal datasets were not modified.")

    print("=" * 60)
    print("Dataset Merging Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()