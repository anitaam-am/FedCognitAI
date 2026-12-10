from pathlib import Path
import pandas as pd
# مسیر پوشه اصلی پروژه
project_folder = Path(__file__).parent
# مسیر فایل تشخیصی
csv_path = project_folder / "data" / "DXSUM_30Nov2026.csv"
# خواندن فایل CSV
df = pd.read_csv(csv_path, low_memory=False)
# نمایش اطلاعات اولیه
# print("Number of rows:", len(df))
# print("Number of columns:", len(df.columns))
# print("\nColumn names:")
# for column in df.columns: print(column)
# print("\nData Types:")
# print(df.dtypes)
# print("\nMissing Values:")
#
# missing_values = df.isnull().sum()

# print(missing_values)
# print("\nDiagnosis Distribution:")
# diagnosis_counts = df["DIAGNOSIS"].value_counts(dropna=False)
# print(diagnosis_counts)
print("\nDiagnosis Distribution by Phase:")
diagnosis_by_phase = pd.crosstab( df["PHASE"], df["DIAGNOSIS"].astype("string").fillna("Missing") )
print(diagnosis_by_phase)