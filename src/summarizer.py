import pandas as pd
from transformers import pipeline
from tqdm import tqdm
import torch

class LegalSummarizer:
    def __init__(self, model_name="sshleifer/distilbart-cnn-12-6"):
        """
        Initializes the summarization pipeline.
        Uses a smaller distilbart model for faster CPU/local inference.
        """
        print(f"Loading model {model_name}...")
        device = 0 if torch.cuda.is_available() else -1
        self.summarizer = pipeline("summarization", model=model_name, device=device)
        print("Model loaded successfully.")

    def chunk_and_summarize(self, text, max_chunk_words=500):
        """
        Summarizes a long document by taking a portion of the text to fit context limits.
        For legal docs, we take the first part (facts) and last part (conclusion).
        """
        words = text.split()
        if len(words) < max_chunk_words:
            input_text = text
        else:
            # Take the first 250 and last 250 words
            first_part = " ".join(words[:max_chunk_words//2])
            last_part = " ".join(words[-max_chunk_words//2:])
            input_text = first_part + " ... " + last_part

        try:
            # max_length of the summary
            summary = self.summarizer(input_text, max_length=130, min_length=30, do_sample=False)
            return summary[0]['summary_text']
        except Exception as e:
            print(f"Summarization error: {e}")
            return "Summary generation failed."

def run_summarization(input_csv, output_csv, sample_size=10):
    """
    Runs the summarization on a sample of the processed dataset.
    """
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} records from {input_csv}")
    
    # Take a small sample for testing the pipeline
    df_sample = df.head(sample_size).copy()
    
    summarizer = LegalSummarizer()
    
    summaries = []
    print("Generating summaries...")
    for text in tqdm(df_sample['text']):
        summaries.append(summarizer.chunk_and_summarize(text))
        
    df_sample['summary'] = summaries
    
    df_sample.to_csv(output_csv, index=False)
    print(f"Saved {len(df_sample)} summaries to {output_csv}")
    
    # Print one example
    if not df_sample.empty:
        print("\n--- Example Summary ---")
        print("Original length:", len(df_sample.iloc[0]['text'].split()), "words")
        print("Summary:", df_sample.iloc[0]['summary'])

if __name__ == "__main__":
    input_path = r"d:\ML project\processed_data.csv"
    output_path = r"d:\ML project\summarized_data.csv"
    run_summarization(input_path, output_path, sample_size=5)
