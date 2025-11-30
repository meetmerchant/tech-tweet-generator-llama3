import arxiv
import openai
from mlx_lm import load, generate
import os
import json

# Configuration
MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"
ADAPTER_PATH = "adapters"
TEST_TOPIC = "Quantum Computing" # Different topic to test generalization
NUM_TEST_SAMPLES = 10

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def fetch_test_papers():
    print(f"Fetching {NUM_TEST_SAMPLES} test papers on '{TEST_TOPIC}'...")
    search = arxiv.Search(
        query=TEST_TOPIC,
        max_results=NUM_TEST_SAMPLES,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    return list(search.results())

def get_judge_score(abstract, thread1, thread2):
    """
    Uses GPT-4 to judge which thread is better.
    """
    prompt = f"""
    You are an expert social media manager for a science publication.
    
    Original Abstract:
    {abstract}
    
    Thread A:
    {thread1}
    
    Thread B:
    {thread2}
    
    Task:
    Which thread is better at being "Viral, Engaging, and Accessible" while remaining accurate?
    
    Output JSON only:
    {{
        "winner": "A" or "B" or "Tie",
        "reasoning": "..."
    }}
    """
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)

def main():
    # 1. Load Models
    print("Loading Base Model...")
    model, tokenizer = load(MODEL_NAME)
    
    print("Loading Fine-Tuned Model (with Adapters)...")
    # MLX loads adapters on top of the base model
    model_ft, tokenizer_ft = load(MODEL_NAME, adapter_path=ADAPTER_PATH)

    # 2. Get Data
    papers = fetch_test_papers()
    
    results = []
    
    for paper in papers:
        print(f"\nEvaluating: {paper.title}")
        
        prompt = f"""
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are a viral science communicator who converts scientific abstracts into engaging Twitter threads.
        Rules:
        1. Third person perspective.
        2. No jargon.
        3. Viral hook.
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        Title: {paper.title}
        Abstract:
        {paper.summary}
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """
        
        # Generate with Base Model (using the raw model object if possible, but MLX load modifies it)
        # Actually, since we loaded the adapter into `model_ft`, we need to be careful.
        # `load` returns a new instance. So `model` is base, `model_ft` is fine-tuned.
        
        print("Generating with Base Model...")
        response_base = generate(model, tokenizer, prompt=prompt, max_tokens=500, verbose=False)
        
        print("Generating with Fine-Tuned Model...")
        response_ft = generate(model_ft, tokenizer_ft, prompt=prompt, max_tokens=500, verbose=False)
        
        # Judge
        print("Judging...")
        verdict = get_judge_score(paper.summary, response_base, response_ft)
        
        print(f"Winner: {verdict['winner']}")
        print(f"Reason: {verdict['reasoning']}")
        
        results.append({
            "title": paper.title,
            "base_thread": response_base,
            "ft_thread": response_ft,
            "winner": verdict['winner'],
            "reasoning": verdict['reasoning']
        })

    # Summary
    wins = sum(1 for r in results if r['winner'] == "B") # Assuming B is FT
    print(f"\nFinal Score: Fine-Tuned Model won {wins}/{len(results)} times.")
    
    # Note: In the loop above, Thread A is Base, Thread B is FT.
    
if __name__ == "__main__":
    main()
