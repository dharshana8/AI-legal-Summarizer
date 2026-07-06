import os
import re
import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm

def extract_text_from_pdf(pdf_path):
    """
    Extracts text from a given PDF file using PyMuPDF.
    """
    text = ""
    try:
        doc = fitz.open(pdf_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return text

def clean_text(text):
    """
    Basic text cleaning: removes extra whitespace.
    """
    # Remove multiple spaces/newlines
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_outcome(text):
    """
    Heuristic to extract case outcome from the text.
    Usually found towards the end of the document.
    """
    # Look at the last 20% of the text for the outcome
    last_part = text[-int(len(text) * 0.2):].lower()
    
    if re.search(r'\bappeal (is )?allowed\b', last_part) or re.search(r'\bpetition (is )?allowed\b', last_part):
        return 'Allowed'
    elif re.search(r'\bappeal (is )?dismissed\b', last_part) or re.search(r'\bpetition (is )?dismissed\b', last_part):
        return 'Dismissed'
    elif re.search(r'\bdisposed of\b', last_part):
        return 'Disposed'
    else:
        return 'Unknown'

def process_judgments(root_dir, target_years, output_csv, sample_size_per_year=None):
    """
    Processes PDF judgments for given years and saves to CSV.
    """
    data = []
    
    for year in target_years:
        year_path = os.path.join(root_dir, str(year))
        if not os.path.isdir(year_path):
            continue
            
        print(f"Processing year {year}...")
        files = [f for f in os.listdir(year_path) if f.lower().endswith('.pdf')]
        
        if sample_size_per_year:
            files = files[:sample_size_per_year]
            
        for filename in tqdm(files):
            pdf_path = os.path.join(year_path, filename)
            raw_text = extract_text_from_pdf(pdf_path)
            
            if not raw_text:
                continue
                
            cleaned_text = clean_text(raw_text)
            outcome = extract_outcome(cleaned_text)
            
            data.append({
                'filename': filename,
                'year': year,
                'text': cleaned_text,
                'outcome': outcome
            })
            
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} records to {output_csv}")
    
    # Print statistics
    print("\nOutcome distribution:")
    print(df['outcome'].value_counts())
    
    return df

if __name__ == "__main__":
    # Define paths
    dataset_root = r"d:\ML project\supreme_court_judgments"
    output_path = r"d:\ML project\processed_data.csv"
    
    # Process a sample from 1950 to test the pipeline
    target_years = ['1950', '1951']
    print(f"Starting extraction for years: {target_years}")
    process_judgments(dataset_root, target_years, output_path, sample_size_per_year=None)
