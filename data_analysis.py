from pathlib import Path
import pandas as pd
# 1. Load ADNI Dataset
project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "data" / "DXSUM_30Nov2026.csv"
df = pd.read_csv(csv_path, low_memory=False)
print("=" * 50)
print("FedCognitAI - Dataset Analysis")
print("=" * 50)
# 2. Dataset Dimensions
print("\n1. Dataset Dimensions")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
# 3. Column Names
print("\n2. Column Names")
print(df.columns.tolist())
# 4. Data Types
print("\n3. Data Types")
print(df.dtypes.to_string())
# 5. Missing Values
print("\n4. Missing Values")
missing_values = df.isnull().sum()
print(missing_values.to_string())
# 6. Diagnosis Distribution
print("\n5. Diagnosis Distribution")
diagnosis_counts = df["DIAGNOSIS"].value_counts(dropna=False)
print(diagnosis_counts.to_string())
# 7. Diagnosis by ADNI Phase
print("\n6. Diagnosis Distribution by Phase")
diagnosis_by_phase = pd.crosstab( df["PHASE"], df["DIAGNOSIS"].astype("string").fillna("Missing") )
print(diagnosis_by_phase.to_string())
# 8. Dementia Records Analysis
dementia = df[df["DIAGNOSIS"] == 3].copy()
print("\n7. DXAD by Phase")
dxad_table = pd.crosstab( dementia["PHASE"], dementia["DXAD"].astype("string").fillna("Missing") )
print(dxad_table.to_string())
print("\n8. DXDDUE by Phase")
dxddue_table = pd.crosstab( dementia["PHASE"], dementia["DXDDUE"].astype("string").fillna("Missing") )
print(dxddue_table.to_string())
print("\n" + "=" * 50)
print("Dataset Analysis Completed Successfully!")
print("=" * 50)