# rag/generator.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import math

# FLAN-T5 small or base (balance of speed and quality)
MODEL_NAME = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def answer_question(contexts, question, max_input_tokens=800, max_output_tokens=128):
    # contexts: list[str] (ordered by relevance)
    # Build prompt but ensure token length fits
    sep = "\n---\n"
    combined = sep.join(contexts)
    # truncate to tokens safely:
    tokens = tokenizer(combined, truncation=True, max_length=max_input_tokens, return_tensors="pt")
    q_tokens = tokenizer(question, return_tensors="pt")
    prompt = "Context:\n" + tokenizer.decode(tokens["input_ids"][0], skip_special_tokens=True) + "\n\nQuestion: " + question + "\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    outputs = model.generate(**inputs, max_new_tokens=max_output_tokens, do_sample=False)
    ans = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return ans
