from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Optional
from langdetect import detect
import re
import nltk
from nltk.corpus import stopwords
from transformers import BertTokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from math import exp, log
from collections import Counter


# Download stopwords (only the first time)
nltk.download('stopwords', quiet=True)

app = FastAPI(title="AI Text Insight API")

# Input schema
class TextInput(BaseModel):
    text: str

# -------------------------------
# Helper Functions
# -------------------------------

def word_count(text: str):
    words = re.findall(r'\b\w+\b', text)
    return len(words)

def char_count(text: str):
    return len(text.replace(" ", ""))

def detect_language(text: str):
    try:
        return detect(text)
    except:
        return "unknown"

def sentiment_analysis(text: str):
    text_lower = text.lower()
    positive_words = ["good", "great", "awesome", "excellent", "happy", "love", "wonderful", "fantastic", "success"]
    negative_words = ["bad", "sad", "terrible", "worst", "hate", "angry", "horrible", "failure", "pain"]

    pos = sum(1 for w in positive_words if w in text_lower)
    neg = sum(1 for w in negative_words if w in text_lower)

    if pos > neg:
        return "Positive"
    elif neg > pos:
        return "Negative"
    else:
        return "Neutral"

def extract_keywords(text: str, top_n: int = 5):
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    filtered = [w for w in words if w not in stopwords.words('english')]
    freq = {}
    for w in filtered:
        freq[w] = freq.get(w, 0) + 1
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in sorted_words[:top_n]]

def summarize_text(text: str):
    words = text.split()
    if len(words) <= 10:
        return text
    else:
        key_part = " ".join(words[:7])
        return f"{key_part} ... (summary)"

# -------------------------------
# Main Endpoint
# -------------------------------
@app.post("/analyze")
def analyze_text(data: TextInput):
    text = data.text

    insights = {
        "word_count": word_count(text),
        "char_count": char_count(text),
        "language_detected": detect_language(text),
        "sentiment": sentiment_analysis(text),
        "keywords": extract_keywords(text),
        "summary": summarize_text(text)
    }
    return {"insights": insights}

# -------------------------------
# Optional Chatbot Endpoint
# -------------------------------
@app.get("/chatbot/")
def chatbot(query: Optional[str] = None):
    if not query:
        return {"message": "Please provide a query, e.g. /chatbot?query=hello"}

    query = query.lower()

    responses = {
        "hello": "Hi there! How can I assist you today?",
        "how are you": "I'm just code, but I'm running smoothly 😄",
        "your name": "I'm the AI Text Insight Bot!",
        "bye": "Goodbye! Have a great day!"
    }

    for key, value in responses.items():
        if key in query:
            return {"response": value}

    return {"response": "I'm not sure how to answer that yet, but I'm learning!"}


# -------------------------------
# BERT Tokenization Endpoint
# -------------------------------


# Load BERT tokenizer globally (only once)
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

@app.post("/tokenize")
def tokenize_text(data: TextInput):
    encoded = tokenizer.encode_plus(
        data.text,
        add_special_tokens=True,
        max_length=64,
        truncation=True,
        padding='max_length',
        return_tensors='pt'
    )

    return {
        "original_text": data.text,
        "tokens": tokenizer.tokenize(data.text),
        "token_ids": encoded['input_ids'].tolist()[0],
        "attention_mask": encoded['attention_mask'].tolist()[0]
    }


tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


class BLEURequest(BaseModel):
    reference_text: str
    candidate_text: str
    max_n: int = 4  # default up to 4-gram


def get_ngrams(tokens, n):
    """Generate n-grams from token list"""
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


@app.post("/bleu-numeric")
def calculate_bleu_numeric(data: BLEURequest):
    # Convert texts to numeric token IDs
    reference_ids = tokenizer.encode(data.reference_text, add_special_tokens=False)
    candidate_ids = tokenizer.encode(data.candidate_text, add_special_tokens=False)

    r = len(reference_ids)
    c = len(candidate_ids)
    N = data.max_n

    precisions = []

    # Calculate n-gram precision for each n
    for n in range(1, N + 1):
        ref_ngrams = Counter(get_ngrams(reference_ids, n))
        cand_ngrams = Counter(get_ngrams(candidate_ids, n))

        overlap = sum((cand_ngrams & ref_ngrams).values())
        total = max(sum(cand_ngrams.values()), 1)

        # Add smoothing: add 1 to numerator and denominator to avoid 0 precision
        p_n = (overlap + 1) / (total + 1)
        precisions.append(p_n)

    # Brevity Penalty
    BP = 1 if c > r else (exp(1 - r / c) if c != 0 else 0)

    # Geometric mean of precisions
    bleu = BP * exp(sum(log(p) for p in precisions) / N)

    return {
        "reference_ids": reference_ids,
        "candidate_ids": candidate_ids,
        "precisions": [round(p, 4) for p in precisions],
        "brevity_penalty": round(BP, 4),
        "bleu_score": round(bleu, 4),
        "bleu_percentage": f"{round(bleu * 100, 2)}%"
    }