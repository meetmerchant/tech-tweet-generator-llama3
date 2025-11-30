import arxiv
import openai
import pandas as pd
import os
import json
import time
from typing import List, Dict

# Configuration
TOPIC = "Artificial Intelligence"
NUM_PAPERS = 50  # Increased from 10 to improve accuracy
OUTPUT_FILE = "training_data.jsonl"

# Initialize OpenAI Client
# Make sure to set OPENAI_API_KEY environment variable
client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def fetch_arxiv_papers(query: str, max_results: int) -> List[Dict]:
    """
    Fetches papers from ArXiv based on a query.
    """
    print(f"Fetching {max_results} papers for query: '{query}'...")
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    papers = []
    for result in search.results():
        papers.append({
            "id": result.entry_id,
            "title": result.title,
            "abstract": result.summary,
            "url": result.pdf_url
        })
    return papers

def generate_twitter_thread(abstract: str, title: str) -> str:
    """
    Uses ChatGPT to convert an abstract into an engaging Twitter thread.
    """
    prompt = f"""
    You are an expert science communicator reporting on new research. Your goal is to take a complex scientific abstract and turn it into an engaging, viral Twitter thread.

    Rules:
    1. **Perspective**: write in the THIRD PERSON (e.g., "The researchers developed...", "This study shows..."). NEVER use "I" or "We". You are reporting on the work, not doing it.
    2. **Simplicity**: Explain ALL technical jargon in plain English. Assume the reader is a smart high school student, not a PhD.
    3. **Structure**:
       - Tweet 1: Hook + Emoji (Why is this cool?)
       - Tweet 2-N: Key findings broken down simply.
       - Last Tweet: Conclusion/Impact.
    4. **Format**: Keep it under 280 characters per tweet. Separate tweets with [TWEET].
    5. **Tone**: Excited but objective.

    Paper Title: {title}
    Abstract:
    {abstract}

    Output the thread now:
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o", # Or gpt-3.5-turbo
            messages=[
                {"role": "system", "content": "You are an expert science communicator."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating thread: {e}")
        return ""

def main():
    # 1. Fetch Papers
    papers = fetch_arxiv_papers(TOPIC, NUM_PAPERS)
    print(f"Found {len(papers)} papers.")

    data_samples = []

    # 2. Generate Threads
    print("Generating Twitter threads...")
    for i, paper in enumerate(papers):
        print(f"Processing {i+1}/{len(papers)}: {paper['title']}")
        
        thread = generate_twitter_thread(paper['abstract'], paper['title'])
        
        if thread:
            # Format for Fine-Tuning (Chat Format)
            # We use a standard chat format: User (Abstract) -> Assistant (Thread)
            sample = {
                "messages": [
                    {"role": "system", "content": "You are a viral science communicator who converts scientific abstracts into engaging Twitter threads."},
                    {"role": "user", "content": f"Title: {paper['title']}\n\nAbstract:\n{paper['abstract']}"},
                    {"role": "assistant", "content": thread}
                ]
            }
            data_samples.append(sample)
        
        # Sleep to avoid hitting rate limits too hard
        time.sleep(1)

    # 3. Save to JSONL
    print(f"Saving {len(data_samples)} samples to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w') as f:
        for sample in data_samples:
            f.write(json.dumps(sample) + '\n')
    
    print("Done! You can now inspect 'training_data.jsonl'")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Please run: export OPENAI_API_KEY='your-key-here'")
    else:
        main()
