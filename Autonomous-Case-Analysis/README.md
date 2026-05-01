# AI Courtroom System

An AI-powered legal analysis platform that runs live legal searches, argues both sides of a case, renders a judge-style ruling, and gets smarter with every case through RAG memory.

---

## What It Does

1. **Upload** case documents (PDF, DOCX, TXT) — FIRs, witness statements, pleadings, statutes
2. **Select** a jurisdiction — India or United States
3. **Ask** a legal question in plain language
4. The system runs **7 AI agents** in sequence and returns:
   - A direct legal answer with statute citations
   - A full prosecution argument (5-point structure)
   - A full defense argument (counters prosecution directly)
   - Contradiction and gap analysis
   - A judge-style ruling with confidence score
   - Follow-up questions to strengthen the case
5. Everything is **saved to memory** (RAG) — future questions benefit from all past cases

---

## Getting Your NVIDIA API Key

The system uses NVIDIA NIM — a free cloud API for running large language models and embeddings.

```
1. Go to  https://build.nvidia.com
2. Click "Sign Up" (free account)
3. In the top-right, click your profile → "API Key"
4. Click "Generate API Key"
5. Copy the key — it starts with  nvapi-
6. Paste it into the sidebar of the app under "Step 1 — NVIDIA API Key"
```

> The key is only stored in your browser session. It is never written to disk.

---

## Legal Databases Used

| Jurisdiction | Database | Method |
|---|---|---|
| **India** | India Code — `indiacode.nic.in` | HTML scraping (BeautifulSoup) |
| **United States** | GovInfo API — `api.govinfo.gov` | REST API, US Code collection |
| **General** | Both databases | Results merged from both |

The live law preview panel in the app updates automatically when you switch jurisdiction — no need to run a full analysis to see which laws are active.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 3. Enter your NVIDIA API key in the sidebar

Paste your `nvapi-...` key into the **Step 1** field in the left sidebar.

---

## Requirements

```
streamlit==1.44.1
requests==2.33.0
beautifulsoup4==4.13.4
openai>=1.30.0       # NVIDIA NIM uses OpenAI-compatible API
numpy>=1.26.0        # cosine similarity for RAG retrieval
pypdf>=4.0.0         # PDF text extraction (no external binary needed)
python-docx>=1.1.0   # DOCX extraction
chardet>=5.2.0       # encoding detection for non-UTF-8 documents
```

---

## Architecture

```
app.py  (Streamlit UI)
│
├── services/
│   ├── case_pipeline.py   — orchestrates all 7 agents
│   ├── legal_search.py    — live India Code + GovInfo search
│   └── rag_store.py       — SQLite + NVIDIA embeddings memory
│
└── utils/
    └── text_extraction.py — PDF / DOCX / TXT extraction
```

### Agent pipeline (runs in order)

```
User question + uploaded files
        │
        ▼
1. RAG Memory Retrieval      ← finds similar past cases, laws, insights
        │
        ▼
2. Answer Agent              ← direct legal answer with statute citations
        │
        ▼
3. Contradiction Agent       ← finds gaps between case facts and laws
        │
        ▼
4. Prosecution Agent         ← builds strongest case for prosecution
        │
        ▼
5. Defense Agent             ← counters prosecution, builds defense theory
        │
        ▼
6. Judge Agent               ← weighs both sides, renders ruling + confidence
        │
        ▼
7. Evolution Agent           ← extracts one strategic insight, saves to memory
        │
        ▼
Result saved to RAG store → improves all future analyses
```

### RAG Memory (how it learns)

Every completed analysis saves four types of entries to `rag_data/memory.db`:

| Type | What is saved |
|---|---|
| `run` | Full Q&A — question, answer, prosecution, defense, judgment, follow-ups |
| `doc` | Uploaded document in 400-word chunks |
| `law` | Each legal search result (title + snippet + source) |
| `insight` | Strategic lesson extracted by the Evolution Agent after each run |

All entries are embedded with NVIDIA `nv-embedqa-e5-v5` (1024-dim vectors) and stored alongside the text in SQLite.

When a new question arrives, the system computes its embedding, runs cosine similarity against the entire memory, and injects the top-matching past cases, laws, and insights into the system prompt of every agent — so the system genuinely improves with use.

---

## LLM & Embedding Models

| Purpose | Model |
|---|---|
| All agents (reasoning) | `meta/llama-3.1-70b-instruct` via NVIDIA NIM |
| Embeddings (memory) | `nvidia/nv-embedqa-e5-v5` via NVIDIA NIM |

Both are accessed through NVIDIA's OpenAI-compatible endpoint:
```
https://integrate.api.nvidia.com/v1
```

---

## File Support

| Format | How it is extracted |
|---|---|
| `.pdf` | `pypdf` — pure Python, no external binary |
| `.docx` | `python-docx` — paragraphs + tables |
| `.txt` / `.md` | `chardet` encoding detection, then decode |

---

## Project Structure

```
AI COURT ROOM/
├── app.py                        main Streamlit application
├── requirements.txt
├── README.md
│
├── services/
│   ├── case_pipeline.py          7-agent pipeline + PipelineResult dataclass
│   ├── legal_search.py           India Code + GovInfo search service
│   └── rag_store.py              SQLite vector memory (save + retrieve)
│
├── utils/
│   └── text_extraction.py        PDF / DOCX / TXT text extraction
│
└── rag_data/
    └── memory.db                 auto-created SQLite database (all memory)
```

---

## Troubleshooting

**"Legal search failed"**
The India Code or GovInfo website may be temporarily unreachable. Try switching jurisdiction or retry after a moment.

**"Processing issue"**
Usually means the NVIDIA API key is missing or invalid. Check the sidebar — the key field shows a green "Key saved" message when valid.

**PDF shows no text**
The PDF may be scanned (image-only). `pypdf` can only extract text-layer PDFs. Convert scanned PDFs with OCR before uploading.

**Memory not growing**
The Evolution Agent requires a valid NVIDIA API key to generate embeddings. Without a key, text is saved but not embedded — retrieval falls back to recency order rather than semantic similarity.

---

## Built With

- [Streamlit](https://streamlit.io) — UI framework
- [NVIDIA NIM](https://build.nvidia.com) — LLM + embedding API
- [pypdf](https://pypdf.readthedocs.io) — PDF extraction
- [python-docx](https://python-docx.readthedocs.io) — DOCX extraction
- [India Code](https://www.indiacode.nic.in) — Indian statute database
- [GovInfo API](https://api.govinfo.gov) — US federal legal database
