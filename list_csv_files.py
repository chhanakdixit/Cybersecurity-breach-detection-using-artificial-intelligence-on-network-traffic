import glob
import os

CSV_FOLDER = r"C:\Users\Hp\Downloads\archive"
all_files = glob.glob(os.path.join(CSV_FOLDER, "**", "*.csv"), recursive=True)
print("CSV files found:", len(all_files))
for f in all_files:
    print(f)
