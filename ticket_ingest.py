import pandas as pd

def read_ticket_file(file):
    df = pd.read_excel(file) if file.name.endswith("xlsx") else pd.read_csv(file)
    return df.iloc[:,0].astype(str).tolist()