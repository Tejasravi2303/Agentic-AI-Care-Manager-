from transformers import pipeline, set_seed

# Use a small instruction-tuned model (free, runs locally).
# You can change to "google/flan-t5-base" or "google/flan-t5-large" if you have more resources.
LLM_MODEL = "google/flan-t5-small"

try:
    generator = pipeline("text2text-generation", model=LLM_MODEL)
    set_seed(42)
    LLM_AVAILABLE = True
except Exception:
    generator = None
    LLM_AVAILABLE = False


def query_llm(prompt: str) -> str:
    """
    Generate a short, helpful reply with a local Hugging Face model.
    Returns a safe fallback message if the model is unavailable.
    """
    if not LLM_AVAILABLE or generator is None:
        return "[LLM_NOT_AVAILABLE] Local LLM not available. Please ensure Hugging Face model is downloaded and enough memory exists."

    try:
        out = generator(prompt, max_length=150, num_return_sequences=1)
        # pipeline returns list of dicts; prefer 'generated_text' or 'text'
        if isinstance(out, list) and len(out) > 0:
            first = out[0]
            return first.get("generated_text") or first.get("text") or str(first)
        return str(out)
    except Exception as e:
        return f"[LLM_ERROR] {e}"

