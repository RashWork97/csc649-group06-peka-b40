"""
The chatbot "brain". 

IMPORTANT: do not change the name, inputs or outputs of answer().
The app (app/app.py) depends on it.

    answer(question) -> (reply, sources)
        reply   : str        the chatbot's answer
        sources : list[str]  the Q&A questions used to make the answer

How it works (RAG):
    1. Load data/faq.csv and data/faq_ms.csv (Question, Answer)
    2. Turn every Q&A into an embedding (a list of numbers) - done once, then cached
    3. For each user question, find the TOP_K best Q&As using HYBRID search:
         - meaning score  : embeddings (understands "doctor" ~ "clinic")
         - keyword score  : BM25 (exact words; rare words like "Sepang" count the most)
       Embeddings alone confuse names that look alike ("Sepang" vs "Chenang"),
       so the keyword score makes exact place and clinic names win.
    4. Give those Q&As to Gemini as context and ask it to answer using ONLY them
"""

import hashlib
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
FAQ_CSV = ROOT / "data" / "faq.csv"
FAQ_CSV_MS = ROOT / "data" / "faq_ms.csv"
CACHE_DIR = ROOT / ".cache"  # ignored by git

DOMAIN = (
    "PeKa B40 panel clinics in Malaysia, and the government health programmes "
    "PeKa Sihat (PeKa B40) and Skim Perubatan MADANI"
)
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
# Tried in order: if one model is busy (503) or over its limit (429), the next one is used.
# "latest" aliases always point to the newest model, so the code doesn't break when Google
# retires an old version (gemini-2.5-flash from the slides is no longer given to new keys).
GEMINI_MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.1-flash-lite"]
TOP_K = 5  # how many Q&As to give Gemini as context
KEYWORD_WEIGHT = 0.5  # 0 = meaning only, 1 = keywords only
SOURCE_CUTOFF = 0.75  # only show sources scoring at least 75% of the best match

REFUSAL = "I am unable to provide the answer at this time, it is beyond my knowledge."

REFUSAL_MS = (
    "Maaf, saya tidak dapat memberikan jawapan buat "
    "masa ini kerana ia di luar pengetahuan saya."
)


# ---------- Bilingual System Prompt ----------

SYSTEM_PROMPT = f"""
You are a helpful bilingual chatbot about {DOMAIN}.

You support English and Malaysian Bahasa Melayu.

Answer the user's question using ONLY the Q&A
context provided to you.

LANGUAGE RULES:

- If the user asks in English, answer in English.
- If the user asks in Bahasa Melayu, answer in
  natural Malaysian Bahasa Melayu.
- Understand casual Malaysian Malay and common
  abbreviations.
- For mixed English and Malay questions, respond
  using the dominant language of the question.
- Do not use Indonesian vocabulary.
- The language of the retrieved context must not
  determine the language of the final answer.

IMPORTANT RULES:

- Do not invent information.
- Preserve official programme names.
- Preserve clinic names, addresses and phone numbers.
- Preserve Google Maps links.
- Do not provide medical diagnosis or medical advice.
- Do not invent clinic opening hours.
- Do not use knowledge outside the provided context.

If the answer is not available in the context,
reply with exactly one of the following messages,
depending on the user's language.

English:
"{REFUSAL}"

Bahasa Melayu:
"{REFUSAL_MS}"

Keep answers short, clear and helpful.

Include clinic phone numbers and Google Maps links
when they are available in the provided context.
"""

load_dotenv(ROOT / ".env")
log = logging.getLogger("chatbot")


# ---------- 1 + 2. Load the Q&A data and embed it (cached) ----------

_cache: dict = {}

# ---------- 1. Load the Q&A data (light) ----------

def _get_df() -> pd.DataFrame:
    if "df" not in _cache:
        datasets = []
        for path in (FAQ_CSV, FAQ_CSV_MS):
            df = pd.read_csv(path)
            if not {"Question", "Answer"}.issubset(df.columns):
                raise ValueError(f"Missing Question or Answer columns: {path}")
            datasets.append(df)
            print(f"{path.name}: {len(df)} Q&A pairs")
        df = pd.concat(datasets, ignore_index=True).dropna(subset=["Question", "Answer"]).copy()
        for column in ("Question", "Answer"):
            df[column] = df[column].astype(str).str.strip()
        df = df[(df["Question"] != "") & (df["Answer"] != "")].reset_index(drop=True)
        if df.empty:
            raise ValueError("The combined dataset is empty.")
        _cache["df"] = df
        print(f"Total valid Q&A pairs: {len(df)}")
    return _cache["df"]

# ---------- 2. Embeddings (heavy, cached on disk) ----------

def _get_index():
    """Returns (embedder, embeddings). Loads sentence-transformers on first use."""
    if "index" not in _cache:
        from sentence_transformers import SentenceTransformer

        df = _get_df()
        texts = (df["Question"] + " " + df["Answer"]).tolist()

        # Cache depends on both datasets and the embedding model.
        file_hash = hashlib.md5(
            FAQ_CSV.read_bytes() + FAQ_CSV_MS.read_bytes() + EMBEDDING_MODEL.encode()
        ).hexdigest()[:12]
        cache_file = CACHE_DIR / f"faq-bilingual-embeddings-{file_hash}.npy"
        embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        embeddings = None
        if cache_file.exists():
            cached = np.load(cache_file)
            if cached.shape == (len(texts), embedder.get_sentence_embedding_dimension()):
                embeddings = cached
                print("Loading cached bilingual embeddings...")
        if embeddings is None:
            print(f"Embedding {len(texts)} Q&A pairs...")
            embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=True)
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache_file, embeddings)
        _cache["index"] = (embedder, embeddings)
    return _cache["index"]


def warm_up() -> None:
    """Load everything now (the app calls this at start-up so the first question is fast)."""
    _get_index()
    _get_bm25()


# ---------- 3a. Keyword search (BM25) ----------
# Words that appear everywhere don't help find the right row
STOPWORDS = {
    "a", "an", "and", "any", "are", "at", "can", "do", "does", "for", "how", "i", "in", "is",
    "it", "me", "my", "near", "of", "on", "or", "the", "there", "to", "what", "where", "which",
    "who", "with", "you", "your","yang", "di", "dengan", "ini", "itu", "juga", "saya", "sudah", "sama", "bagi", "bukan", "oleh", "dari"
}

STOPWORDS.update({
    "apa", "apakah", "siapa", "siapakah", "ke", "dan", "atau",
    "untuk", "adakah", "ada", "nak", "mahu", "kat", "mana",
    "ialah", "adalah", "terdapat",

    # Common Malaysian Malay shortforms
    "yg", "dgn", "utk", "sy", "sya",
    "awk", "pd", "dlm", "sbg",
    "je", "jer", "shj", "ni", "tu",
    "jg", "dh", "dah", "sje",
})


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class BM25:
    """Classic keyword ranking: rewards rare words that appear in a (short) document."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [Counter(_tokens(d)) for d in documents]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_length = max(float(self.lengths.mean()), 1.0)
        self.k1, self.b = k1, b
        doc_freq = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_length)
        for word in set(_tokens(query)):
            if word not in self.idf:
                continue
            tf = np.array([d.get(word, 0) for d in self.docs], dtype=float)
            result += self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return result


# Keywords are matched against the QUESTION column: it holds the clinic name, city and state,
# and is short, so a "Which clinics are in Sepang?" row isn't buried by long answers.

def _get_bm25() -> BM25:
    # Keywords are matched against the QUESTION column: it holds the clinic name, city and
    # state, and is short, so a "Which clinics are in Sepang?" row isn't buried by long answers.
    if "bm25" not in _cache:
        _cache["bm25"] = BM25(_get_df()["Question"].tolist())
    return _cache["bm25"]


# ---------- 3. Hybrid retrieval ----------

def _search(query: str, k: int = TOP_K):
    """Returns (top rows, best meaning score of ALL rows, best raw keyword score of ALL rows)."""
    df = _get_df()
    embedder, embeddings = _get_index()

    # Meaning score: cosine similarity (embeddings are normalised), roughly 0..1
    q = embedder.encode([query], normalize_embeddings=True)[0]
    meaning = embeddings @ q

    # Keyword score: scaled so the best match = 1 (all 0 if no word matches)
    raw = _get_bm25().scores(query)
    best_keyword = float(raw.max())
    keywords = raw / best_keyword if best_keyword > 0 else raw

    score = (1 - KEYWORD_WEIGHT) * meaning + KEYWORD_WEIGHT * keywords
    top = np.argsort(-score)[:k]
    rows = df.iloc[top].copy()
    rows["score"] = score[top]
    return rows, float(meaning.max()), best_keyword


def retrieve(question: str, k: int = TOP_K) -> pd.DataFrame:
    return _search(question, k)[0]


# ---------- 5. Ask Gemini to answer from that context ----------

def _ask_gemini(prompt: str, api_key: str) -> str | None:
    """Tries each model in turn. Returns the reply text, or None if every model failed."""
    from google import genai
    from google.genai import types

    if "client" not in _cache:
        _cache["client"] = genai.Client(api_key=api_key)
    for model in GEMINI_MODELS:
        try:
            response = _cache["client"].models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            )
            reply = (response.text or "").strip()
            if reply:
                return reply
        except Exception as error:
            # shown in the terminal, not to the user
            log.warning("[Gemini error] %s -> %s: %s", model, type(error).__name__, error)
    return None


def answer(question: str) -> tuple[str, list[str]]:
    if not question or not question.strip():
        return "Please enter a question. / Sila masukkan soalan.", []

    # Greeting handling (no retrieval or API call).
    greeting = question.strip().lower()
    greeting = re.sub(r"[!?.,]+$", "", greeting).strip()

    english_greetings = {
        "hi", "hello", "hey",
        "good morning",
        "good afternoon",
        "good evening"
    }

    malay_greetings = {
        "hai", "helo", "salam",
        "assalamualaikum",
        "assalamualaikum wbt",
        "selamat pagi",
        "selamat petang",
        "selamat malam"
    }

    if greeting in english_greetings:
        return (
            "Hello! Welcome to B40 Health Assistant. "
            "How can I help you today?",
            []
        )

    if greeting in malay_greetings:
        return (
            "Hai! Selamat datang ke B40 Health Assistant. "
            "Bagaimana saya boleh membantu anda hari ini?",
            []
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "The chatbot is not set up yet: GEMINI_API_KEY is missing from the .env file.", []

    rows = retrieve(question)
    context = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in zip(rows["Question"], rows["Answer"]))
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nRespond in the language of the user question."

    # Only show sources that are nearly as relevant as the best one
    best = rows["score"].max()
    sources = rows.loc[rows["score"] >= SOURCE_CUTOFF * best, "Question"].tolist()

    reply = _ask_gemini(prompt, api_key)
    if reply is None:  # every model failed
        return "Sorry, the limit is reached or the service is busy. Please try again in a moment.", []

    if reply in (REFUSAL, REFUSAL_MS):
        sources = []  # nothing relevant was used
    return reply, sources
