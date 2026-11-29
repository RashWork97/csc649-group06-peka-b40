# CSC649 Group Project – B40 Health Assistant (RAG Chatbot)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?logo=uv&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-chat_UI-F97316?logo=gradio&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-Flash_Lite-8E75B2?logo=googlegemini&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-all--MiniLM--L6--v2-FFD21E?logo=huggingface&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-hybrid_search-0A7E8C)

> **Status:** Working sample chatbot. The domain (PeKa B40 clinics) is still to be confirmed by the group and the lecturer. The repo name will change once it is final.

A chatbot that helps Malaysians in the **B40** income group:

- **Find PeKa B40 panel clinics:** address, phone number and Google Maps link, by clinic name, town or state
- **Understand the government health programmes:** **PeKa Sihat** (PeKa B40) and **Skim Perubatan MADANI**: who is eligible, what is covered, how to apply

It is a **RAG (Retrieval-Augmented Generation)** chatbot, as taught in Week 5: it answers **from our own dataset**, not from the AI's memory, shows the **sources** it used, and says it doesn't know when the answer isn't in the data.

---

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [How it works (overview)](#2-how-it-works-overview)
3. [The dataset: where it comes from and how it becomes Q&A](#3-the-dataset)
4. [Chunking](#4-chunking)
5. [Embedding](#5-embedding)
6. [Retrieval (hybrid search)](#6-retrieval-hybrid-search)
7. [Generating the answer with Gemini](#7-generating-the-answer-with-gemini)
8. [User interface (Gradio)](#8-user-interface-gradio)
9. [User guidance and error handling](#9-user-guidance-and-error-handling)
10. [Settings you can tune](#10-settings-you-can-tune)
11. [Evaluation](#11-evaluation)
12. [Limitations](#12-limitations)
13. [Why RAG and not fine-tuning?](#13-why-rag-and-not-fine-tuning)
14. [Project structure](#14-project-structure)
15. [How to run](#15-how-to-run)
16. [How to work on this repo](#16-how-to-work-on-this-repo)
17. [Important dates](#17-important-dates)

---

## 1. Purpose and scope

The slides say: *"Define the scope first: what the chatbot can answer, and what it cannot."*

| It CAN answer | It CANNOT answer |
|---|---|
| Where a PeKa B40 clinic is, and its phone number and map link | Clinic **opening hours** (not in our data) |
| Which PeKa B40 clinics are in a town, city or state | "Nearest clinic to me" (no GPS / distance search) |
| How many clinics there are per state / in Malaysia | Medical advice, diagnosis, medicine questions |
| What PeKa Sihat (PeKa B40) and Skim Perubatan MADANI are, eligibility, benefits, how to apply | Anything outside these topics (sports, news, etc.) |

When it cannot answer, it replies exactly:

> **"I am unable to provide the answer at this time, it is beyond my knowledge."**

Its type, using the categories in the slides, is **Information retrieval**: answering questions from a body of knowledge.

---

## 2. How it works (overview)

This follows the **RAG pipeline** slide: **indexing** happens once, and **answering** happens for every question.

```mermaid
flowchart LR
    subgraph INDEXING["INDEXING (once)"]
        direction LR
        A["Source data<br/>clinics.csv + ProtectHealth FAQ"] --> B["Turn into Q&A pairs<br/>faq.csv"]
        B --> C["Each Q&A = 1 chunk"]
        C --> D["Embed every chunk<br/>all-MiniLM-L6-v2"]
        D --> E[("Vector store<br/>.cache/*.npy")]
        C --> F[("Keyword index<br/>BM25")]
    end

    subgraph ANSWERING["ANSWERING (every question)"]
        direction LR
        Q["User question"] --> G["Embed question"]
        Q --> H["Keyword score"]
        G --> I["Hybrid search<br/>top 5 Q&As"]
        H --> I
        E -.-> I
        F -.-> I
        I --> J["Prompt = Q&As + question<br/>+ system prompt"]
        J --> K["Gemini<br/>with fallback"]
        K --> L["Answer + sources"]
    end
```

| Step | File | Slide it comes from |
|---|---|---|
| Build the Q&A dataset | `data/faq.csv` | *Data collection and preprocessing* |
| Chunk, embed, retrieve | `src/chatbot.py` | *Step 1 / Step 2 / Project RAG with a Q&A CSV* |
| System prompt + grounded answer | `src/chatbot.py` | *Configure, don't train* / *Step 3: generate a grounded answer* |
| Chat page | `app/app.py` | *A chat interface with Gradio* |
| Error handling | `src/chatbot.py`, `app/app.py` | *Designing for users: guidance and error handling* |

---

## 3. The dataset

The slides ask for *"Your own CSV: Question, Answer, at least 30 pairs"* and for `data/` to contain *"your CSV and its source"*. We have **5,130 Q&A pairs** built from two sources.

### 3.1 Sources

| Source | What it contains | File | How we got it |
|---|---|---|---|
| **PeKa B40 provider list** (`bms.pekab40.com.my/provider/index`) | 4,661 panel clinics: name, address, postcode, city, state, phone, Google Maps link, latitude/longitude | `data/clinics.csv` | Collected from the public provider list in **July 2024**, then cleaned |
| **ProtectHealth FAQ** (`protecthealth.com.my/faqs/`) | Official FAQ of ProtectHealth (under the Ministry of Health) | `data/protecthealth_faq.csv` | Taken from the public FAQ page (the site's `robots.txt` allows it) and saved as CSV |

From the ProtectHealth FAQ we keep only the **patient-facing** programmes:

| Programme | Q&As | Kept? |
|---|---|---|
| Skim Perubatan MADANI | 22 | Yes |
| PeKa Sihat (= "Skim Peduli Kesihatan for the B40 group", i.e. PeKa B40) | 29 | Yes |
| Vaksin Covid | 37 | No. Skipped: aimed at healthcare providers, and the programme has ended |

### 3.2 Cleaning (preprocessing)

The slide says: *Clean, Structure, Format, Protect.*

| Slide step | What we did |
|---|---|
| **Clean** | Removed a stray `'` in front of every phone number (an Excel artefact), removed trailing commas in addresses, collapsed extra spaces, removed 1 exact duplicate clinic (4,661 → 4,660). One clinic with no city takes the city of another clinic with the same postcode. |
| **Structure** | One question, one answer per row (see 3.3) |
| **Format** | Saved as CSV with columns `Question,Answer` → `data/faq.csv` |
| **Protect** | No personal data: only clinic (business) names, addresses and clinic phone numbers. No patient data, no IC numbers. |

### 3.3 Turning the data into Q&A pairs

Our clinic data is a **table, not Q&A**, so we turned it into Q&A pairs using fixed question templates:

```mermaid
flowchart TD
    A[("clinics.csv<br/>4,660 clinics")] --> B["1 Q&A per clinic<br/>Where is X and how can I contact it?"]
    A --> C["1 Q&A per city<br/>Which clinics are in CITY?"]
    A --> D["1 Q&A per state<br/>How many clinics in STATE?"]
    A --> E["1 Q&A overall<br/>How many clinics in Malaysia?"]
    F[("protecthealth_faq.csv<br/>51 Q&As")] --> G["Copied as-is<br/>+ programme name added"]
    B & C & D & E & G --> H[("faq.csv<br/>5,130 Q&A pairs")]
```

| Type | Count | Example question | Example answer |
|---|---|---|---|
| Programme FAQ | 51 | What is PeKa Sihat? (PeKa B40) | Skim Peduli Kesihatan for the B40 group (PeKa Sihat) is a Government initiative… |
| Per clinic | 4,660 | Where is 16 JAM KLINIK HAMKA in Labu, Negeri Sembilan and how can I contact it? | 16 JAM KLINIK HAMKA is a PeKa B40 panel clinic located at 39-G Aras Bawah, …, 71900 Labu, Negeri Sembilan. Phone: +606-7923407. Google Maps: … |
| Per city | 402 | Which PeKa B40 clinics are in Batu Caves, Selangor? | There are 54 PeKa B40 panel clinics in Batu Caves, Selangor: CARECLINICS KLINIK SERI INDAH (+603-61883335); … |
| Per state | 16 | How many PeKa B40 clinics are there in Perlis? | There are 36 PeKa B40 panel clinics in Perlis, across … cities/towns: … |
| Overall | 1 | How many PeKa B40 clinics are there in Malaysia? | There are 4660 PeKa B40 panel clinics in Malaysia: Selangor (1199), Johor (473), … |

Details:
- **Why per-city and per-state rows?** Retrieval only returns the top 5 rows. Without a ready-made "list" row, the bot could never answer "which clinics are in Batu Caves?" (54 clinics) or count them.
- **Clinic chains:** when the same clinic name appears twice in the same city (e.g. two *KLINIK INTER-MED* in Kuala Lumpur), the address is added to the question, so every question is unique.
- **Programme names:** FAQ questions that don't say which programme they belong to get it added, e.g. *"List of Criteria for GPs (Skim Perubatan MADANI)"*.

---

## 4. Chunking

The slides explain chunking for **long documents** (`chunk_text(size=300, overlap=50)`, about 200–400 words per chunk with 10–20% overlap).

We **don't need that step**, because of what the *Project RAG with a Q&A CSV* slide says:

> *"Your dataset is already chunked: each Q&A pair is one chunk."*

Every row of `faq.csv` is short and self-contained, so **1 row = 1 chunk**. The "chunking" work happens earlier, in section 3.3, where the clinic table is turned into small Q&A pairs.

---

## 5. Embedding

The slide says: *"An embedding turns text into a list of numbers. Texts with similar meaning get similar numbers."*

| | |
|---|---|
| Model | **`all-MiniLM-L6-v2`** (sentence-transformers), the same model as the slides |
| What we embed | `Question + Answer` of every row, so the address in the answer is searchable too |
| Output | 384 numbers per Q&A, normalised so that a dot product = cosine similarity |
| Runs on | **CPU** (free, no GPU). Mac GPU support (MPS) crashed on older macOS, so we force CPU. |
| Speed | First start: about 80 seconds to embed 5,130 Q&As. After that it's **cached** in `.cache/` and loads instantly. |
| Cache | The cache file name includes a fingerprint of `faq.csv`. If the CSV changes, it is re-embedded automatically and the old cache is deleted. `.cache/` is not committed to git. |

---

## 6. Retrieval (hybrid search)

The slide's retrieval: *"embed the question, compare it with every chunk (cosine similarity), and keep the top-k most similar."*

### The problem we found
Embeddings understand **meaning**, but they are weak at **exact names**. During testing:

| Question | Meaning-only result |
|---|---|
| "where is the clinic near **Sepang**?" | Top results were *CHENANG* Clinic (Perlis) and *Chenang* Clinic (Langkawi), because "Chenang" *looks like* "Sepang" to the model. Only 1 of the 5 results was in Sepang. |
| "any clinic in **Kepong**?" | All 5 results were wrong towns: Ketereh, Jeli, Kulim, Langkawi, Kuala Krai |

### The fix: hybrid search (meaning + keywords)
**Hybrid search** = combining **meaning search** (embeddings) with **keyword search** (BM25), so each one covers the other's weakness:

| | Meaning search (embeddings) | Keyword search (BM25) |
|---|---|---|
| Good at | Different wording: "who can join" ≈ "who is eligible" | Exact names: "Sepang", "Kepong", "Klinik Asiah" |
| Bad at | Names that look alike: "Sepang" vs "Chenang" | Different wording: "doctor" does not match "clinic" |

Each Q&A gets **both scores** and we mix them:

```mermaid
flowchart LR
    Q["User question"] --> M["Meaning score<br/>embedding cosine similarity"]
    Q --> K["Keyword score<br/>BM25 on the Question column"]
    M --> S["Final score =<br/>0.5 x meaning + 0.5 x keyword"]
    K --> S
    S --> T["Top 5 Q&As<br/>sent to Gemini"]
    S --> U["Sources shown to user<br/>only those within 75% of the best score"]
```

- **Meaning score** (embeddings): understands that "doctor" ≈ "clinic" and "who can join" ≈ "who is eligible".
- **Keyword score** (**BM25**, the classic search-engine formula): rewards **rare** words that appear in a row. A word like "Sepang" is rare, so it counts a lot. A word like "clinic" is everywhere, so it counts very little. Common words ("where", "is", "the"…) are ignored. Implemented in about 30 lines in `src/chatbot.py`, with no extra library.
- **Final score** = `0.5 × meaning + 0.5 × keyword` (the keyword score is scaled so the best match = 1).

### Result (same questions, after the fix)

| Question | Meaning only (before) | Hybrid (after) |
|---|---|---|
| clinic near **Sepang** | 1 of 5 in Sepang | **5 of 5 in Sepang**, including "Which clinics are in Sepang?" |
| any clinic in **Kepong** | 0 of 5 | 4 Kepong clinics |
| **Klinik Asiah** phone number | Tied with KLINIK SOO, KLINIK MALAYSIA… | KLINIK ASIAH clearly first (0.87 vs 0.39) |
| What is PeKa B40? | Correct | Correct (stronger match) |

### Showing only relevant sources
Gemini receives the **top 5** Q&As, but the user only sees sources that score **at least 75% of the best one**. This keeps the source list short and trustworthy.

---

## 7. Generating the answer with Gemini

### 7.1 System prompt ("Configure, don't train")
The slides say Gemini can't be trained from scratch. Instead, we configure it with a **system prompt** that sets its role, tasks, boundaries and style:

```text
You are a helpful chatbot about PeKa B40 panel clinics in Malaysia, and the government
health programmes PeKa Sihat (PeKa B40) and Skim Perubatan MADANI.
Answer the user's question using ONLY the Q&A context you are given.
If the answer is not in the context, reply with exactly:
"I am unable to provide the answer at this time, it is beyond my knowledge."
Do not make up clinics, addresses, phone numbers or opening hours.
Keep answers short and helpful. Include the phone number and Google Maps link when you mention a clinic.
```

### 7.2 Grounded prompt
As in *Step 3: generate a grounded answer*, the prompt contains the retrieved Q&As plus the question:

```text
Context:
Q: Where is KLINIK ASIAH in Miri, Sarawak and how can I contact it?
A: KLINIK ASIAH is a PeKa B40 panel clinic located at ... Phone: ... Google Maps: ...

Q: ...   (5 Q&As in total)

Question: Klinik Asiah phone number
```

The "way out" from the slides ("say 'I don't know' instead of guessing") is our refusal sentence.

### 7.3 Gemini models and fallback
The slides use `gemini-2.5-flash`, but **Google no longer gives that model to new API keys** (error: *"This model models/gemini-2.5-flash is no longer available to new users"*). During testing, the newest Flash model was also sometimes **overloaded** (error *503 UNAVAILABLE: "This model is currently experiencing high demand"*).

So we try several models **in order** until one works:

```python
GEMINI_MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.1-flash-lite"]
```

```mermaid
flowchart TD
    P["Prompt ready"] --> A{"gemini-flash-lite-latest<br/>works?"}
    A -- yes --> R["Return answer + sources"]
    A -- "no: 503 busy / 429 limit / error" --> B{"gemini-flash-latest<br/>works?"}
    B -- yes --> R
    B -- no --> C{"gemini-3.1-flash-lite<br/>works?"}
    C -- yes --> R
    C -- no --> E["Friendly message:<br/>Sorry, the limit is reached or the service is busy..."]
```

- **Flash-Lite first:** the fastest and cheapest, with higher free-tier limits. Our answers are already in the retrieved Q&As, so the model only needs to rephrase them.
- **"latest" aliases** always point to Google's newest model, so the code doesn't break when Google retires an old version.
- Every failure is **printed in the terminal** (`[Gemini error] <model> -> ...`) for developers, and is never shown to the user.

---

## 8. User interface (Gradio)

As on the *A chat interface with Gradio* slide, `app/app.py` uses `gr.ChatInterface`, which gives a chat window, input box and history in a few lines. The UI **only calls `answer()`**: *"Keep the chatbot logic separate from the UI."*

> **Important: do not change** the name, inputs or outputs of `answer(question) -> (reply, sources)` in `src/chatbot.py`. The app depends on it.

---

## 9. User guidance and error handling

Based on the slide *What users need from a chatbot*:

| User need (slide) | What our chatbot does |
|---|---|
| Correct answers | Answers only from `faq.csv` (trusted sources), not from Gemini's memory |
| Trust | Shows the **sources** (the Q&A questions it used) under each answer |
| Honesty | Out-of-scope → *"I am unable to provide the answer at this time, it is beyond my knowledge."* |
| Clear guidance | The page description explains what it can help with. Empty input → *"Please type a question, e.g. …"* |
| Graceful errors | API errors → *"Sorry, the limit is reached or the service is busy. Please try again in a moment."* No tracebacks. Missing key → a clear setup message |
| Privacy | No personal data in the dataset. API keys live in `.env`, never in git |

---

## 10. Settings you can tune

All in `src/chatbot.py`:

| Setting | Default | What it does |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | `5` | How many Q&As are given to Gemini |
| `KEYWORD_WEIGHT` | `0.5` | `0` = meaning only, `1` = keywords only |
| `SOURCE_CUTOFF` | `0.75` | Higher = fewer sources shown |
| `GEMINI_MODELS` | 3 models | Order in which Gemini models are tried |

---

## 11. Evaluation

We follow the slide *How to evaluate a RAG chatbot*:

| What to check | Question to ask | How we check it |
|---|---|---|
| Retrieval | Did the top-k chunks contain the answer? | Look at the sources shown (see the before/after table in section 6) |
| Correctness | Is the answer right? | Compare the answer with the source data (`clinics.csv` / the ProtectHealth FAQ) |
| Faithfulness | Is every claim supported by the chunks? | Check the answer against the sources |
| Refusal | Does it refuse out-of-scope questions? | Ask out-of-scope questions (e.g. "Who won the 2022 World Cup?") |
| Usefulness | Is the answer clear and helpful? | Rate 1–5, or ask a classmate |

---

## 12. Limitations

**Data**
- **Clinic list is from July 2024.** Some clinics may have closed, moved or changed phone numbers.
- **No opening hours.** The bot refuses and gives the phone number instead.
- **No "nearest clinic".** We have latitude/longitude, but no distance search.
- **Kuala Lumpur areas.** All 390 KL clinics have City = "Kuala Lumpur", so areas like Kepong are only found through clinic names and addresses, not as a city list.
- **Very long lists.** Big cities (e.g. Kuala Lumpur, 390 clinics) produce very long answers.

**RAG** (slide: *RAG has limitations too*)
- **Bad retrieval → bad answer.** If the right Q&A isn't in the top 5, the bot refuses or answers wrongly. Hybrid search reduces this but doesn't remove it.
- **Can still hallucinate.** The prompt forbids it, but Gemini may still add details. Always check the sources.
- **Privacy.** The question and retrieved Q&As are sent to Google's servers. Don't type personal information.
- **Speed and cost.** Every answer is one Gemini call. The free tier has rate limits, which is why we have the fallback models.

**Language**
- **English only.** The embedding model is English-only, so questions in Malay may retrieve poorly.

---

## 13. Why RAG and not fine-tuning?

From the slide *RAG or fine-tuning?*:

| | RAG (what we use) | Fine-tuning |
|---|---|---|
| Update knowledge | Update the rows in `faq.csv` | Retrain the model |
| Shows sources | Yes | No |
| Cost and skill | Low, no GPU | Needs data, GPUs and time |
| Best for | Facts that change (clinic lists!) | Style, tone |

Clinic lists change often and users need to trust the answers, so **RAG is the right choice**.

---

## 14. Project structure

```text
.
├── README.md                     ← this file
├── pyproject.toml / uv.lock      ← libraries (managed by uv)
├── requirements.txt              ← generated by uv, for pip users
├── .env.example                  ← copy to .env and add your Gemini key
├── data/
│   ├── clinics.csv               ← source: 4,661 PeKa B40 clinics (July 2024)
│   ├── protecthealth_faq.csv     ← source: 51 programme Q&As
│   └── faq.csv                   ← THE DATASET: 5,130 Question,Answer pairs
├── src/
│   └── chatbot.py                ← embedding, hybrid retrieval, prompt, Gemini + fallback
├── app/
│   └── app.py                    ← Gradio chat page
└── docs/                         ← diagrams, slides, meeting notes
```

---

## 15. How to run

We use **[uv](https://docs.astral.sh/uv/)** to manage Python and libraries. You don't need to install Python yourself; uv does it.

### First time only

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh                        # Mac / Linux
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
#    then close and reopen your terminal

# 2. Download the project
git clone https://github.com/YazidYaakub/csc649-groupNN-rag-chatbot.git
cd csc649-groupNN-rag-chatbot

# 3. Add your Gemini API key (free at https://ai.google.dev -> Get API key)
cp .env.example .env             # Windows: copy .env.example .env
#    then open .env and paste your key
```

Use **your own** Gemini key. Sharing one key across the group hits the free-tier limits quickly.

### Every time

```bash
uv sync            # install / update libraries (the first run downloads PyTorch, so use good Wi-Fi)
uv run app/app.py  # start the chatbot
```

Open the link it prints (usually http://127.0.0.1:7860). The **first** start takes about 80 seconds to embed the dataset; after that it starts in seconds.

Try:
- *Where is Klinik Asiah and what is the phone number?*
- *Which PeKa B40 clinics are in Batu Caves?*
- *What is PeKa B40?*
- *Who is eligible for Skim Perubatan MADANI?*
- *Who won the 2022 World Cup?* (should refuse)

### Adding a new library

```bash
uv add <library-name>     # e.g. uv add numpy
uv export --no-hashes --no-header --no-emit-project -o requirements.txt
```
Commit `pyproject.toml`, `uv.lock` **and** `requirements.txt` together. `requirements.txt` is **generated**, so don't edit it by hand.

---

## 16. How to work on this repo

The lecturer checks our GitHub history, so **everyone must commit from their own account**.

### Rules
- **Commit from your own GitHub account**, not someone else's laptop
- **At least 10 meaningful commits each**, on **5+ different days**, across **3+ weeks**. Commit a little every week. Don't do it all on the last day.
- **One GitHub Issue per task.** Take an Issue, then work on it.
- **Every change gets its own new branch** (made from `main`), then a Pull Request (PR) back into `main`. A teammate must review it before it is merged.
- **Never commit API keys.** Put your key in `.env` (copy `.env.example`). `.env` is already ignored by git.
- **Never push directly to `main`.** Always use a Pull Request.
- **Never force-push.**
- **Only edit files in your own folder** unless you agreed it with the team.

### Branch names

Never work directly on `main`. Make a **new branch for every change**, named `<type>/<short-description>`:

| Prefix | Use it when you… | Example |
|--------|------------------|---------|
| `feat/` | add something new | `feat/gemini-retrieval`, `feat/example-questions` |
| `fix/` | fix a bug | `fix/empty-input-crash` |
| `chore/` | tidy up, update docs, data or setup (no new feature) | `chore/update-readme`, `chore/add-30-qa-pairs` |
| `perf/` | make it faster or better without new features | `perf/cache-embeddings` |

Use lowercase and dashes, no spaces.

### Step by step (each task)
```bash
# 1. Get the latest code
git checkout main
git pull

# 2. Make a new branch for your task
git checkout -b feat/example-questions

# 3. Do your work, then save it
git add .
git commit -m "Add example questions to chat page (#12)"

# 4. Upload your branch
git push -u origin feat/example-questions
```
5. On GitHub, click **"Compare & pull request"**. Make sure the base branch is **`main`**, write what you changed, and ask a teammate to review.
6. Once it is approved, merge it. Done!

### Using AI tools (ChatGPT / Claude / Cursor, etc.)
That's fine, but:
- Tell the AI which folder you own and ask it **not to touch other folders**
- **Read and understand** what it wrote. You will have to explain your part in the presentation.
- Test it before you open a PR

---

## 17. Important dates

| When | What |
|------|------|
| Week 5 | Pick and register our domain |
| **By 8 Nov** | Add lecturer (**tengkuzatul**) to the repo |
| 23–29 Nov | Submission |
| 30 Nov – 6 Dec | Presentation |
