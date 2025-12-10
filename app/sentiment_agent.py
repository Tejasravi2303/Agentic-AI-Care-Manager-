from transformers import pipeline

# explicitly set model to avoid "default" warning
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True
)

URGENT_KEYWORDS = [
    "chest pain", "shortness of breath", "bleeding", "severe pain",
    "fainting", "can't breathe", "cannot breathe", "emergency", "suicidal",
    "vomit blood", "blackout", "unresponsive"
]

def analyze_sentiment(message: str):
    """
    Returns (sentiment_label, urgent_bool)
    """
    label = "Neutral"
    try:
        res = sentiment_pipeline(message[:512])[0]
        lab = res.get("label", "").upper()
        if "NEG" in lab:
            label = "Negative"
        elif "POS" in lab:
            label = "Positive"
    except Exception:
        label = "Neutral"

    urgent = any(k in message.lower() for k in URGENT_KEYWORDS)
    return label, urgent
