import pandas as pd
import pdfplumber
import io

# REPLACE THIS WITH YOUR ACTUAL FILE NAME
TEST_FILENAME = "kk.pdf"  # <--- Change this to your file name (e.g., .xlsx, .csv)

def debug_file():
    print(f"🕵️‍♂️ DEBUGGING FILE: {TEST_FILENAME}")
    
    try:
        # 1. Try Opening as PDF
        if TEST_FILENAME.lower().endswith('.pdf'):
            print("   -> Attempting to read as PDF...")
            with pdfplumber.open(TEST_FILENAME) as pdf:
                all_text = [p.extract_table() for p in pdf.pages]
                data = [row for page in all_text if page for row in page]
                df = pd.DataFrame(data)
                print(f"   ✅ PDF Read Success! Found {len(df)} rows.")

        # 2. Try Opening as Excel
        elif TEST_FILENAME.lower().endswith(('.xlsx', '.xls')):
            print("   -> Attempting to read as Excel...")
            df = pd.read_excel(TEST_FILENAME)
            print(f"   ✅ Excel Read Success! Found {len(df)} rows.")

        # 3. Try Opening as CSV
        elif TEST_FILENAME.lower().endswith('.csv'):
            print("   -> Attempting to read as CSV...")
            df = pd.read_csv(TEST_FILENAME)
            print(f"   ✅ CSV Read Success! Found {len(df)} rows.")
            
        else:
            print("   ❌ Unsupported file format.")
            return

        # 4. PRINT WHAT WE FOUND
        print("\n🔎 HERE ARE THE COLUMNS WE FOUND:")
        print(df.columns.tolist())
        
        print("\n👀 HERE ARE THE FIRST 5 ROWS:")
        print(df.head(5))

        # 5. TEST EXTRACTION LOGIC
        print("\n🧪 TESTING EXTRACTION:")
        found_symbol = False
        
        # Convert everything to string for search
        df_str = df.astype(str)
        
        for col in df_str.columns:
            # Check if this column looks like it has symbols (e.g., ends with .NS or upper case text)
            sample = str(df_str[col].iloc[1]) if len(df) > 1 else ""
            print(f"   - Column '{col}' sample data: {sample}")
            
            if "SYMBOL" in str(col).upper() or "SCRIP" in str(col).upper():
                print(f"     ✅ FOUND POSSIBLE SYMBOL COLUMN: {col}")
                found_symbol = True

        if not found_symbol:
            print("\n⚠️ WARNING: Could not find a column named 'Symbol' or 'Scrip'.")
            print("   - This is why the upload is failing.")
            print("   - Rename your column in the file to 'Symbol' and try again.")
        else:
            print("\n✅ LOOKS GOOD! The Processor should work.")

    except Exception as e:
        print(f"\n❌ CRITICAL ERROR READING FILE: {e}")

if __name__ == "__main__":
    debug_file()