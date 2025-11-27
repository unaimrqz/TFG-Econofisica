from pypdf import PdfReader
import sys

pdf_path = r"c:\Users\gshad\Desktop\Universidad\TFG-Econofisica\references\Apuntes_FE_2025.pdf"
txt_path = r"c:\Users\gshad\Desktop\Universidad\TFG-Econofisica\references\Apuntes_FE_2025.txt"

try:
    reader = PdfReader(pdf_path)
    with open(txt_path, "w", encoding="utf-8") as f:
        for page in reader.pages:
            text = page.extract_text()
            if text:
                f.write(text)
                f.write("\n\n")
    print("Success")
except Exception as e:
    print(f"Error: {e}")
