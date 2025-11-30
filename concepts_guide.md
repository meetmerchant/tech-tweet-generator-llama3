# 🎓 The Interview Guide to LLM Fine-Tuning

This guide is designed to help you explain these concepts confidently in an interview. It covers the "What", "Why", and "How" of the technology we are using.

## 1. The Big Picture: Why Fine-Tune?

**Interviewer Question:** *"Why did you fine-tune a model instead of just using RAG or Prompt Engineering?"*

**Your Answer:**
*   **Prompt Engineering** is for *instruction*: telling the model what to do. It hits a ceiling when the task requires a specific **style**, **tone**, or **format** that is hard to describe in words.
*   **RAG (Retrieval Augmented Generation)** is for *knowledge*: giving the model new facts (e.g., your company's internal documents).
*   **Fine-Tuning** is for *behavior*: changing **how** the model thinks and speaks.
*   **In this project:** I wanted the model to adopt a specific "Viral Science Communicator" persona. Prompting can get close, but fine-tuning burns this behavior into the weights, making it faster, cheaper (shorter prompts), and more consistent.

---

## 2. Quantization (Making it fit)

**Interviewer Question:** *"How did you run a 3 Billion parameter model on a laptop?"*

**Your Answer:**
*   I used **4-bit Quantization**.
*   Standard models use **FP16** (16-bit Floating Point numbers) for each weight.
    *   3B params * 2 bytes (16 bits) = **6 GB VRAM** (plus overhead).
*   **INT4** (4-bit Integer) reduces each weight to just 0.5 bytes.
    *   3B params * 0.5 bytes = **~1.5 GB VRAM**.
*   **Trade-off:** You lose a tiny bit of precision (like saving a PNG as a high-quality JPG), but the model runs 4x faster and uses 4x less RAM.

---

## 3. LoRA (Low-Rank Adaptation)

**Interviewer Question:** *"Did you retrain the whole model? That sounds expensive."*

**Your Answer:**
*   No, I used **LoRA**.
*   **Full Fine-Tuning** updates all 3B parameters. It's slow and unstable (catastrophic forgetting).
*   **LoRA** freezes the pre-trained weights ($W$). It adds two tiny matrices ($A$ and $B$) to each layer.
    *   $W_{new} = W + (A \times B)$
*   We only train $A$ and $B$. This is often **< 1% of the total parameters**.
*   **Analogy:** Instead of rewriting the entire textbook (Full FT), I just added sticky notes with corrections (LoRA). The original text is still there, but the model reads the notes.

### Key Hyperparameters:
*   **Rank (r)**: The size of the matrices $A$ and $B$.
    *   Low Rank (e.g., 8 or 16): Good for simple tasks (style, format).
    *   High Rank (e.g., 64 or 128): Better for complex reasoning or learning new facts.
    *   *We used r=16 because we are teaching style, not physics.*
*   **Alpha ($\alpha$)**: The scaling factor. How "loud" the sticky notes are.
    *   Usually set to $2 \times Rank$.

---

## 4. QLoRA (Quantized LoRA)

**Interviewer Question:** *"What is QLoRA?"*

**Your Answer:**
*   It combines the two concepts above.
*   We load the base model in **4-bit** (Quantization).
*   We attach the **LoRA adapters** in **16-bit** (High precision).
*   During training, we backpropagate through the 4-bit weights into the 16-bit adapters.
*   **Result:** You can fine-tune huge models (like Llama-3-70B) on a single GPU.

---

## 5. Evaluation (LLM-as-a-Judge)

**Interviewer Question:** *"How do you know your model is good? Loss curves are not enough."*

**Your Answer:**
*   Traditional metrics like **BLEU** or **ROUGE** (word overlap) are bad for creative writing.
*   I used **LLM-as-a-Judge**.
*   I take a test set of abstracts.
*   I generate threads using my **Fine-Tuned Model** and the **Base Model**.
*   I feed both to **GPT-4** (the Judge) and ask it to pick the winner based on specific criteria:
    1.  **Engagement** (Viral potential).
    2.  **Accuracy** (Did it hallucinate?).
    3.  **Clarity** (No jargon).
*   This gives me a "Win Rate" (e.g., "My model beat the base model 80% of the time").

---

## 6. The Stack (Apple MLX)

**Interviewer Question:** *"Why MLX and not PyTorch?"*

**Your Answer:**
*   I'm working on Apple Silicon (M3).
*   **PyTorch (MPS)** is good, but **MLX** is a framework designed *specifically* for Apple Silicon by Apple Research.
*   It has **Unified Memory Architecture** optimizations. It allows the CPU and GPU to share memory instantly without copying data back and forth.
*   This makes it significantly faster for local LLM inference and training on Macs.

---

## 7. Advanced: DPO (Direct Preference Optimization)

**Interviewer Question:** *"How do you align the model to human preferences beyond just copying text?"*

**Your Answer:**
*   **SFT (Supervised Fine-Tuning)** is what we did: "Here is an abstract, here is the thread, copy this."
*   **DPO** is the next level. You give the model **pairs** of answers:
    *   **Chosen:** A great, viral thread.
    *   **Rejected:** A boring or inaccurate thread.
*   The model learns to *increase* the probability of the chosen answer and *decrease* the probability of the rejected one.
*   This is how models like ChatGPT are "aligned" to be helpful and safe (RLHF), but DPO is mathematically simpler and more stable than PPO (Proximal Policy Optimization).

---

## 8. Advanced: Model Merging (Fuse)

**Interviewer Question:** *"How do you deploy this? Do you always need to load the base model + adapters?"*

**Your Answer:**
*   For development, keeping them separate is fine.
*   For **deployment**, we usually **Merge (Fuse)** the adapters into the base model.
*   Remember $W_{new} = W + (A \times B)$.
*   We literally do this addition math on the weights and save a single, standalone model file.
*   **Benefit:** No inference latency penalty. The model is just as fast as the original base model.

---

## 9. The Ecosystem: PEFT, Unsloth, & Axolotl

**Interviewer Question:** *"I see you used MLX. Have you used PEFT or Unsloth? How do they compare?"*

**Your Answer:**

### **Hugging Face PEFT (Parameter-Efficient Fine-Tuning)**
*   **What is it?** The industry standard library for LoRA, QLoRA, and other techniques (Prefix Tuning, P-Tuning).
*   **Platform:** Works on everything (NVIDIA GPUs, CPUs, etc.). Built on top of PyTorch.
*   **Comparison:** If I were training on a cloud GPU (like A100), I would use PEFT. Since I am on a Mac, MLX is much more optimized.

### **Unsloth**
*   **What is it?** A library that manually optimizes the math of backpropagation.
*   **Superpower:** It makes fine-tuning **2-5x faster** and uses **50% less memory** than standard PEFT/PyTorch.
*   **Limitation:** Currently only works on NVIDIA GPUs.
*   **Use Case:** If I had a small budget for cloud compute, I'd use Unsloth on a T4 GPU (free on Colab) to get the job done fast.

### **Axolotl**
*   **What is it?** A "No-Code" wrapper around PEFT and Unsloth.
*   **Workflow:** You write a single YAML config file (`config.yaml`) defining your model, dataset, and hyperparameters. Then you just run `accelerate launch -m axolotl.cli.train config.yaml`.
*   **Why it's popular:** It handles all the messy boilerplate code (loading data, saving checkpoints, logging to WandB) for you. It's the standard for serious open-source model builders.
