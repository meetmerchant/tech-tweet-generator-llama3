import gradio as gr
from mlx_lm import load, generate

# Configuration
MODEL_NAME = "mlx-community/Llama-3.2-3B-Instruct-4bit"
ADAPTER_PATH = "adapters"

print("Loading model (this may take a few seconds)...")
model, tokenizer = load(MODEL_NAME, adapter_path=ADAPTER_PATH)

def generate_thread(title, abstract):
    prompt = f"""
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are a viral science communicator who converts scientific abstracts into engaging Twitter threads.
    Rules:
    1. Third person perspective.
    2. No jargon.
    3. Viral hook.
    <|eot_id|><|start_header_id|>user<|end_header_id|>
    Title: {title}
    Abstract:
    {abstract}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    
    response = generate(model, tokenizer, prompt=prompt, max_tokens=600, verbose=True)
    return response

# Custom CSS for a premium look
custom_css = """
.container { max_width: 900px; margin: auto; padding-top: 20px; }
h1 { text-align: center; font-family: 'Helvetica Neue', sans-serif; color: #333; margin-bottom: 10px; }
.subtitle { text-align: center; color: #666; margin-bottom: 30px; font-size: 1.1em; }
.gr-button-primary { background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%); border: none; }
.gr-box { border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
"""

with gr.Blocks() as demo:
    with gr.Column(elem_classes="container"):
        gr.Markdown("# 🧬 Viral Science Thread Generator")
        gr.Markdown("<div class='subtitle'>Turn dense scientific abstracts into engaging Twitter threads using your fine-tuned Llama-3 model.</div>")
        
        with gr.Row():
            with gr.Column(scale=1):
                title_input = gr.Textbox(
                    label="Paper Title", 
                    placeholder="e.g. Attention Is All You Need",
                    elem_classes="gr-box"
                )
                abstract_input = gr.Textbox(
                    label="Abstract", 
                    lines=12, 
                    placeholder="Paste the abstract here...",
                    elem_classes="gr-box"
                )
                submit_btn = gr.Button("Generate Thread 🚀", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                output_text = gr.Markdown(
                    label="Generated Thread",
                    value="*Your generated thread will appear here...*",
                    elem_classes="gr-box"
                )
    
    submit_btn.click(
        fn=generate_thread,
        inputs=[title_input, abstract_input],
        outputs=output_text
    )

    gr.Markdown("---")
    gr.Markdown("<div style='text-align: center; color: #888;'>Powered by Llama-3, MLX, and LoRA Fine-Tuning</div>")

if __name__ == "__main__":
    demo.launch(css=custom_css, theme=gr.themes.Soft())
