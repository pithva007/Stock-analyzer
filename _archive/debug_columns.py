import pandas as pd

FILE_PATH = "I11702_Holding_Report.xlsx"  # Your file

def inspect_columns():
    try:
        # Read the file
        # We assume the header is roughly where we found it before, or just read the first few rows
        df = pd.read_excel(FILE_PATH, header=None) 
        
        print(f"📄 Raw Data (First 15 rows) of {FILE_PATH}:")
        print("-" * 50)
        
        # Print the first 15 rows so we can visually spot the header
        for i, row in df.head(15).iterrows():
            # Convert row to a clean string list
            clean_row = [str(val).strip() for val in row.values if str(val) != 'nan']
            print(f"Row {i}: {clean_row}")

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    inspect_columns()