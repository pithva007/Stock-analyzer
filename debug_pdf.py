import pdfplumber

TARGET_PDF = "Kk.pdf"  # Make sure this name matches exactly

print(f"🕵️‍♂️ Inspecting {TARGET_PDF}...")

try:
    with pdfplumber.open(TARGET_PDF) as pdf:
        page = pdf.pages[0]  # Look at the first page
        
        # 1. Try to get Raw Text
        text = page.extract_text()
        
        print("\n--- 📄 RAW TEXT CONTENT ---")
        if text:
            print(text[:1000])  # Print first 1000 characters
            print("\n---------------------------")
            print("✅ GOOD NEWS: The PDF contains readable text!")
        else:
            print("❌ BAD NEWS: The PDF appears to be empty or an image.")
            
except Exception as e:
    print(f"❌ Critical Error: {e}")