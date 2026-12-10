from pathlib import Path
import pandas as pd
# 1. Load DXSUM dataset
project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "data" / "DXSUM_30Nov2026.csv"
df = pd.read_csv(csv_path, low_memory=False)
# 2. Create an empty Target column
df["TARGET"] = pd.Series( pd.NA, index=df.index, dtype="string" )
# 3. Assign CN and MCI labels
df.loc[df["DIAGNOSIS"] == 1, "TARGET"] = "CN"
df.loc[df["DIAGNOSIS"] == 2, "TARGET"] = "MCI"
# 4. Identify Alzheimer's dementia in ADNI1
adni1_ad = ( (df["PHASE"] == "ADNI1") & (df["DIAGNOSIS"] == 3) & (df["DXAD"] == 1) )
# 5. Identify Alzheimer's dementia in later phases
later_ad = ( (df["PHASE"].isin(["ADNIGO", "ADNI2", "ADNI3", "ADNI4"])) & (df["DIAGNOSIS"] == 3) & (df["DXDDUE"] == 1) )
# 6. Assign AD label
ad_mask = adni1_ad | later_ad
df.loc[ad_mask, "TARGET"] = "AD"
# 7. Identify other types of dementia
adni1_other = ( (df["PHASE"] == "ADNI1") & (df["DIAGNOSIS"] == 3) & (df["DXOTHDEM"] == 1) )
later_other = ( (df["PHASE"].isin(["ADNIGO", "ADNI2", "ADNI3", "ADNI4"])) & (df["DIAGNOSIS"] == 3) & (df["DXDDUE"] == 2) )
other_dementia = adni1_other | later_other
# 8. Identify dementia with unknown cause
unknown_dementia = ( (df["DIAGNOSIS"] == 3) & (~ad_mask) & (~other_dementia) )
# 9. Display Target distribution
print("\nTarget Distribution:")
print(df["TARGET"].value_counts(dropna=False))
print("\nExcluded Records:")
print("Other dementia:",int(other_dementia.sum()))
print("Unknown dementia cause:", int(unknown_dementia.sum()))
print("TEAM without diagnosis:", int((df["DIAGNOSIS"] == 10).sum()))
print("Missing diagnosis:", int(df["DIAGNOSIS"].isna().sum()))
print("\nTarget Distribution by Phase:")
print(pd.crosstab( df["PHASE"], df["TARGET"].fillna("Excluded") ))
print("\nTarget Analysis Completed!")