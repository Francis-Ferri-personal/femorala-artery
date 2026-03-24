import pandas as pd
import json
import os
from loguru import logger

def convert_metadata(xlsx_path, json_path):
    if not os.path.exists(xlsx_path):
        logger.error(f"Source Excel file not found: {xlsx_path}")
        return

    # Read the Excel file
    df = pd.read_excel(xlsx_path)
    
    # Clean column names (strip whitespace)
    df.columns = df.columns.astype(str).str.strip()
    
    # Process Case names: "Case 1" -> "Case1"
    df['Case'] = df['Case'].astype(str).str.replace(' ', '')
    
    # Columns to drop
    cols_to_drop = ['patient id', 'comment', 'Unnamed: 13', 'Rotation angle']
    actual_drops = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=actual_drops)

    # Labels to convert to boolean
    labels = ["High position", "Low position", "Aneurysm", "Dissection", "Stenosis", "Obstruction", "Abnormal"]
    for label in labels:
        if label in df.columns:
            df[label] = df[label].apply(lambda v: True if str(v).strip() == '0' else False)
    
    # Convert dataframe to dictionary
    data = df.to_dict(orient='records')
    
    # Write to JSON file
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)
    
    logger.success(f"Successfully converted {xlsx_path} to {json_path}")

if __name__ == "__main__":
    # Assuming run from project root
    xlsx_path = "metadata.xlsx"
    json_path = "metadata.json"
    convert_metadata(xlsx_path, json_path)
