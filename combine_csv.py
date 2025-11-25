# === combine_csv.py (Final Version) ===
import pandas as pd
import glob
import os
import sys

# This is the location of your downloaded files.
path_to_csvs = r"C:\Users\Hp\Downloads\archive"

print(f"--- Starting Data Combination ---")
print(f"Looking for CSV files in: {path_to_csvs}")

if not os.path.isdir(path_to_csvs):
    print(f"❌ FATAL ERROR: The directory was not found.")
    sys.exit()

all_files = glob.glob(os.path.join(path_to_csvs, "*.csv"))

if not all_files:
    print(f"❌ FATAL ERROR: No CSV files were found in the directory.")
    sys.exit()

print(f"Found {len(all_files)} files to combine.")

try:
    df_list = [pd.read_csv(f) for f in all_files]
    combined_df = pd.concat(df_list, ignore_index=True)

    # This is the name of the file we are creating.
    output_path = r"d:/python/CICIDS2017_Combined.csv"

    print(f"\nCombining files...")
    combined_df.to_csv(output_path, index=False)

    print(f"\n✅ Success! All files have been combined.")
    print(f"New file saved at: {output_path}")

except Exception as e:
    print(f"❌ FATAL ERROR: An error occurred: {e}")