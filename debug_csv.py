import pandas as pd

# Use the same path as your main script
BINARY_PATH = r"C:\Users\Hp\Downloads\archive\CICIDS2017 Dataset\Binary Classification\CICIDS2017.csv"

print(f"--- Inspecting File: {BINARY_PATH} ---")

try:
    # We will try to read only the first 10 rows to see the structure
    df = pd.read_csv(BINARY_PATH, nrows=10)

    print("\n--- Basic Inspection Results ---")
    print(f"Shape detected by pandas: {df.shape}")
    print("\nColumns detected by pandas:")
    print(list(df.columns))
    
    print("\n--- First 5 Rows of Data (as seen by pandas) ---")
    print(df.head())

except FileNotFoundError:
    print(f"\nERROR: The file was not found at the path. Please double-check.")
except Exception as e:
    print(f"\nAn error occurred while reading the file: {e}")