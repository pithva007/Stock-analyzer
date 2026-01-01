import pdfplumber

FILENAME = "kk.pdf"  # Your file

def check_text():
    print(f"🕵️‍♂️ INSPECTING TEXT IN: {FILENAME}")
    
    with pdfplumber.open(FILENAME) as pdf:
        # Check Page 1
        page = pdf.pages[0]
        text = page.extract_text()
        
        if not text:
            print("\n❌ NO TEXT FOUND.")
            print("   -> This PDF is likely a Scanned Image.")
            print("   -> Solution: Convert it to Excel or CSV online first.")
        else:
            print("\n✅ TEXT FOUND! Here is the first 500 characters:\n")
            print("-" * 40)
            print(text[:500])
            print("-" * 40)
            print("\n👉 GOOD NEWS: We can read it. I will update the processor for you.")

if __name__ == "__main__":
    check_text()