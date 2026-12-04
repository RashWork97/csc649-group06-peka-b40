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

import difflib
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
EMBED_MAX_SEQ_LEN = 128  # tokens per row; lower (e.g. 96) = faster, but more text is cut off
EMBED_CHUNK_SIZE = 500  # rows per progress update (the loading page moves every 500 rows)
EMBED_BATCH_SIZE = 64  # rows embedded at once; bigger is usually faster (use less if RAM is tight)
TOP_K = 5  # how many Q&As to give Gemini as context
KEYWORD_WEIGHT = 0.5  # 0 = meaning only, 1 = keywords only
SOURCE_CUTOFF = 0.75  # only show sources scoring at least 75% of the best match

MAX_HISTORY_TURNS = 6  # last 3 user + 3 bot messages are given to Gemini
FOLLOW_UP_MAX_WORDS = 4  # questions this short are joined to the previous question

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

# Progress info the web page reads to show a loading screen
STATUS: dict = {"ready": False, "message": "Starting...", "done": 0, "total": 0, "error": None}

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

def _pick_device() -> str:
    """Use a GPU if there is one (10-30x faster than CPU), otherwise CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _text_key(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _get_index():
    """Returns (embedder, embeddings). Loads sentence-transformers on first use.

    Embeddings are cached PER ROW (keyed by a hash of the text), so editing or adding rows
    only re-embeds those rows instead of the whole 10,000-row file.
    """
    if "index" not in _cache:
        from sentence_transformers import SentenceTransformer

        df = _get_df()
        texts = (df["Question"] + " " + df["Answer"]).tolist()
        keys = [_text_key(t) for t in texts]

        embedder = SentenceTransformer(EMBEDDING_MODEL, device=_pick_device())
        embedder.max_seq_length = EMBED_MAX_SEQ_LEN  # longer text is cut off anyway; cap = faster

        safe_model = EMBEDDING_MODEL.replace("/", "_")
        cache_file = CACHE_DIR / f"embeddings-{safe_model}-{EMBED_MAX_SEQ_LEN}.npz"

        store: dict[str, np.ndarray] = {}
        if cache_file.exists():
            try:
                with np.load(cache_file, allow_pickle=False) as data:
                    store = dict(zip(data["keys"].tolist(), data["vectors"]))
                print("Loading cached bilingual embeddings...")
            except Exception as error:  # corrupt cache: just rebuild it
                log.warning("Could not read embedding cache (%s); rebuilding.", error)
                store = {}

        # only embed rows we have never seen (duplicates are embedded once)
        missing = {k: t for k, t in zip(keys, texts) if k not in store}
        if missing:
            print(f"Embedding {len(missing)} new Q&A pairs ({len(texts) - len(missing)} cached)...")
            new_keys = list(missing)
            STATUS.update(message="Embedding Q&A pairs (first run only, this can take a few minutes)...",
                          done=0, total=len(new_keys))
            chunks = []
            for start in range(0, len(new_keys), EMBED_CHUNK_SIZE):
                batch = [missing[k] for k in new_keys[start:start + EMBED_CHUNK_SIZE]]
                chunks.append(embedder.encode(batch, batch_size=EMBED_BATCH_SIZE, normalize_embeddings=True))
                STATUS["done"] = min(start + EMBED_CHUNK_SIZE, len(new_keys))
                print(f"  embedded {STATUS['done']}/{STATUS['total']}")
            new_vectors = np.vstack(chunks)
            store.update(zip(new_keys, new_vectors))
            store = {k: store[k] for k in dict.fromkeys(keys)}  # drop rows no longer in the CSVs
            CACHE_DIR.mkdir(exist_ok=True)
            np.savez(
                cache_file,
                keys=np.array(list(store)),
                vectors=np.stack(list(store.values())).astype("float32"),
            )

        embeddings = np.stack([store[k] for k in keys])
        _cache["index"] = (embedder, embeddings)
    return _cache["index"]


def warm_up() -> None:
    """Load everything now (the app calls this at start-up so the first question is fast)."""
    try:
        STATUS.update(ready=False, error=None, message="Loading data and model...")
        _get_index()
        STATUS.update(message="Building keyword index...", done=0, total=0)
        _get_bm25()
        STATUS.update(ready=True, message="Ready")
    except Exception as error:
        STATUS.update(error=str(error), message="Start-up failed")
        raise


# ---------- 3a. Keyword search (BM25) ----------
# Words that appear everywhere don't help find the right row
STOPWORDS = {
    # English stopwords
    "a", "an", "and", "any", "are", "at", "can", "do", "does",
    "for", "how", "i", "in", "is", "it", "me", "my", "near",
    "of", "on", "or", "the", "there", "to", "what", "where",
    "which", "who", "with", "you", "your",

    # Malay stopwords
    "yang", "di", "dengan", "ini", "itu", "juga", "saya",
    "sudah", "sama", "bagi", "bukan", "oleh", "dari",
    "dan", "atau", "untuk", "ke", "daripada", "pada",
    "adalah", "akan", "telah", "tidak", "ada", "apa",
    "siapa", "mana", "berapa", "bagaimana", "boleh",
    "sila", "kami", "kita", "mereka", "dia", "nya"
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


# ---------- 3b. Cleaning the question for searching (typos, Malay, follow-ups) ----------
# Common Malay words -> English words the dataset uses. The Malay word is KEPT and the English
# one is ADDED, so names like "Negeri Sembilan" or "Bandar Baru Bangi" still match.
MALAY_TO_ENGLISH = {
    "mana": "where", "dimana": "where", "kat": "in", "di": "in", "dekat": "near",
    "berdekatan": "near", "nombor": "number", "telefon": "phone", "tel": "phone",
    "alamat": "address", "berapa": "how many", "bilangan": "number", "jumlah": "total",
    "negeri": "state", "bandar": "city", "layak": "eligible", "kelayakan": "eligibility",
    "syarat": "criteria", "mohon": "apply", "memohon": "apply", "permohonan": "application",
    "daftar": "register", "bagaimana": "how", "macam": "how", "apa": "what",
    "faedah": "benefit", "manfaat": "benefit", "percuma": "free", "bayaran": "fee",
    "kos": "cost", "klinik": "clinic", "kesihatan": "health", "doktor": "doctor",
    "buka": "open", "waktu": "hours", "masa": "hours",
}


def _get_vocab() -> dict[str, list[str]]:
    """All words in the dataset, grouped by first letter (used to fix typos)."""
    if "vocab" not in _cache:
        df = _get_df()
        words = set(re.findall(r"[a-z]{4,}", " ".join(df["Question"]).lower()))
        words |= set(re.findall(r"[a-z]{4,}", " ".join(df["Answer"]).lower()))
        by_letter: dict[str, list[str]] = {}
        for w in sorted(words):
            by_letter.setdefault(w[0], []).append(w)
        _cache["vocab"] = by_letter
    return _cache["vocab"]


def normalise_query(text: str) -> str:
    """Used only for SEARCHING (Gemini still receives the user's original words)."""
    vocab = _get_vocab()
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        # Typo fix: unknown word that is very close to a known one ("sepng" -> "sepang").
        # Kept strict on purpose, so real words ("near", "halal") are not changed by mistake:
        # only words of 5+ letters, a very close match, and never a SHORTER word.
        if len(word) >= 5 and word.isalpha() and word not in MALAY_TO_ENGLISH:
            candidates = vocab.get(word[0], [])
            if word not in candidates:
                if word.endswith("s") and word[:-1] in candidates:  # "kliniks" -> "klinik"
                    word = word[:-1]
                else:
                    close = difflib.get_close_matches(word, candidates, n=3, cutoff=0.85)
                    close = [c for c in close if len(c) >= len(word)]
                    if close:
                        word = close[0]
        out.append(word)
        if word in MALAY_TO_ENGLISH:
            out.append(MALAY_TO_ENGLISH[word])
    return " ".join(out)


def _retrieval_query(question: str, turns: list[tuple[str, str]]) -> str:
    """A very short follow-up ("how about Sabah?") is joined to the previous user question."""
    last_user = next((text for role, text in reversed(turns) if role == "user"), None)
    if last_user and len(_tokens(question)) <= FOLLOW_UP_MAX_WORDS:
        return f"{last_user} {question}"
    return question


# ---------- 3c. Chat history, small talk and sentiment ----------

def _history_to_turns(history) -> list[tuple[str, str]]:
    """Accepts Gradio history (list of {"role","content"} dicts, or [user, bot] pairs)."""

    def clean(content) -> str:
        if isinstance(content, list):  # multimodal content: keep the text parts
            content = " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        if not isinstance(content, str):
            return ""
        # the app adds "**Sources:** ..." under answers; it is not part of what the bot said
        return re.split(r"\n+\*\*Sources:\*\*", content)[0].strip()

    turns: list[tuple[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role, text = item.get("role"), clean(item.get("content"))
            if role in ("user", "assistant") and text:
                turns.append((role, text))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user, bot = clean(item[0]), clean(item[1])
            if user:
                turns.append(("user", user))
            if bot:
                turns.append(("assistant", bot))
    return turns[-MAX_HISTORY_TURNS:]


def _format_history(turns: list[tuple[str, str]]) -> str:
    return "\n".join(
        f"{'User' if role == 'user' else 'Assistant'}: {text[:500]}" for role, text in turns
    )


# ---------- 3. Hybrid retrieval ----------

def _search(query: str, k: int = TOP_K):
    """Returns (top rows, best meaning score of ALL rows, best raw keyword score of ALL rows)."""
    df = _get_df()
    embedder, embeddings = _get_index()

    # Meaning score: cosine similarity (embeddings are normalised), roughly 0..1
    q = embedder.encode([normalise_query(query)], normalize_embeddings=True)[0]
    meaning = embeddings @ q

    # Keyword score: scaled so the best match = 1 (all 0 if no word matches)
    raw = _get_bm25().scores(normalise_query(query))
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


# ----------6. Greetings, thanks and goodbye (no search, no Gemini call) ----------

GREETING_REPLY = (
    "Hello! I'm the B40 Health Assistant. I can help you find PeKa B40 panel clinics "
    "(address, phone number, map) and explain PeKa Sihat and Skim Perubatan MADANI. "
    "What would you like to know?"
    "<br><br>"
    
    "Hi! Saya ialah Pembantu Kesihatan B40. Saya boleh membantu anda mencari klinik panel PeKa B40 "
    "(alamat, nombor telefon, peta) dan menerangkan tentang PeKa Sihat serta Skim Perubatan MADANI. "
    "Apakah yang ingin anda ketahui?"
)
THANKS_REPLY = (
    "You're welcome! I'm glad I could help. Ask me anything else about PeKa B40 clinics "
    "or the health programmes."
    "<br><br>"
    
    "Sama-sama! Saya gembira dapat membantu anda. Tanyakan kepada saya apa-apa soalan lain "
    "berkaitan klinik PeKa B40 atau program kesihatan."
)
BYE_REPLY = "Goodbye! Take care and stay healthy. <br><br>Selamat tinggal! Jaga diri dan kekal sihat."
    
GREETING_WORDS = {
    "hi", "hai", "hello", "hey", "salam", "assalamualaikum", "good", "morning", "afternoon",
    "evening", "selamat", "pagi", "petang", "malam", "there",
}
BYE_WORDS = {"bye", "goodbye", "see", "you", "later", "selamat", "tinggal", "jumpa", "lagi"}
THANKS_WORDS = {"thanks", "thank", "thx", "tq", "ty", "terima", "kasih"}
# a message is "thanks" only if EVERY word is one of these (so "thanks but the number is wrong" is not)
THANKS_ALLOWED = THANKS_WORDS | {
    "you", "so", "much", "very", "a", "lot", "really", "that", "was", "it", "is", "for",
    "your", "help", "helpful", "great", "awesome", "good", "nice", "perfect", "excellent",
    "bagus", "banyak", "mantap", "terbaik", "hebat",
}


def _small_talk(question: str) -> str | None:
    """Returns a ready-made reply for hello / thanks / bye, or None for a real question."""
    words = re.findall(r"[a-z0-9']+", question.lower())
    if not words:
        return None
    if all(w in GREETING_WORDS for w in words):
        return GREETING_REPLY
    if all(w in BYE_WORDS for w in words):
        return BYE_REPLY
    if set(words) & THANKS_WORDS and all(w in THANKS_ALLOWED for w in words):
        return THANKS_REPLY
    return None


def answer(question: str, history=None) -> tuple[str, list[str]]:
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
            GREETING_REPLY,
            []
        )

    if greeting in malay_greetings:
        return (
           GREETING_REPLY,
           []
        )

    reply = _small_talk(question)  # hello / thanks / bye: fixed reply, no search, no Gemini
    if reply:
        return reply, []

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "The chatbot is not set up yet: GEMINI_API_KEY is missing from the .env file.", []

    turns = _history_to_turns(history)  # the last 6 chat messages

    # a short follow-up ("how about Sabah?") is joined to the previous question for the search
    rows = retrieve(_retrieval_query(question, turns))
    context = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in zip(rows["Question"], rows["Answer"]))
    parts = []
    if turns:
        parts.append(f"Conversation so far:\n{_format_history(turns)}")
    parts.append(f"Context:\n{context}")
    parts.append(f"Question: {question}")
    prompt = "\n\n".join(parts)

    # Only show sources that are nearly as relevant as the best one
    best = rows["score"].max()
    sources = rows.loc[rows["score"] >= SOURCE_CUTOFF * best, "Question"].tolist()

    reply = _ask_gemini(prompt, api_key)
    if reply is None:  # every model failed
        return "Sorry, the limit is reached or the service is busy. Please try again in a moment.", []

    if reply in (REFUSAL, REFUSAL_MS):
        sources = []  # nothing relevant was used
    return reply, sources