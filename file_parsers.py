import pandas as pd
import pdfplumber

def read_csv_excel(file):
    df = pd.read_excel(file) if file.name.endswith("xlsx") else pd.read_csv(file)
    return "\n".join(df.astype(str).apply(lambda r: " ".join(r), axis=1))

def read_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def parse_file(file):
    name = file.name.lower()
    if name.endswith(("csv", "xlsx")):
        return read_csv_excel(file)
    elif name.endswith("pdf"):
        return read_pdf(file)
    else:
        raise ValueError("Unsupported file type")