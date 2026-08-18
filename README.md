# NovaTech Internal Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about internal company documents — HR policy, onboarding, engineering standards, security policy, and the product knowledge base — using Groq-hosted LLMs, LangChain, and Chroma.

## Features

- Chat interface built with Streamlit
- Retrieves relevant document chunks with a local sentence-transformer embedding model (`all-MiniLM-L6-v2`)
- Answers grounded only in retrieved context, with source documents shown per answer
- Auto-builds the vector index from `data/*.txt` on first run, then reuses the persisted index
- Dockerized for deployment on Render

## Tech Stack

| Layer            | Tool                                      |
|-------------------|--------------------------------------------|
| UI                | Streamlit                                  |
| Orchestration     | LangChain (LCEL / Runnables)               |
| LLM               | Groq (`qwen/qwen3.6-27b`)                  |
| Embeddings        | HuggingFace `sentence-transformers`        |
| Vector store      | Chroma                                     |
| Deployment        | Docker + Render                            |

## Project Structure

```
deployment/
├── app.py              # Streamlit chat UI
├── rag_pipeline.py      # Document loading, chunking, embedding, retrieval chain
├── data/                 # Source .txt documents indexed by the chatbot
├── chroma_db/            # Persisted vector index (auto-generated, gitignored)
├── requirements.txt
├── Dockerfile
├── render.yaml           # Render Blueprint config
├── .streamlit/config.toml
└── .env                  # GROQ_API_KEY (gitignored, never committed)
```

## Setup (Local)

1. **Clone the repo and create a virtual environment**
   ```bash
   git clone <your-repo-url>
   cd deployment
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   # source .venv/bin/activate # macOS/Linux
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your Groq API key**

   Create a `.env` file in the project root:
   ```
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
   Get a free key at [console.groq.com](https://console.groq.com).

4. **Run the app**
   ```bash
   streamlit run app.py
   ```
   The first run builds the Chroma index from `data/` — this takes a little longer. Subsequent runs load the persisted index.

## Adding Your Own Documents

Drop additional `.txt` files into `data/`, then delete the `chroma_db/` folder and restart the app to force a rebuild of the index with the new content.

## Deployment (Render + Docker)

This repo includes a `Dockerfile` and `render.yaml` for one-click deployment on [Render](https://render.com):

1. Push this repo to GitHub.
2. On Render, create a **New Web Service** and connect the repo — Render will detect `render.yaml` and the `Dockerfile` automatically.
3. In the service's **Environment** tab, add `GROQ_API_KEY` with your actual key (it's marked as a secret in `render.yaml`, so Render will prompt for it rather than reading it from the repo).
4. Deploy. First build takes a few minutes since it installs `sentence-transformers` and builds the vector index on container startup.
5. Render free-tier services spin down after inactivity — the first request after idle time will be slower (cold start).

## Notes

- `.env`, `.venv/`, and `chroma_db/` are all gitignored — never commit real API keys or the local index.
- The model `qwen/qwen3.6-27b` is used because Groq deprecated `llama-3.3-70b-versatile` in August 2026; swap the model name in `rag_pipeline.py`'s `get_llm()` if Groq's lineup changes again.
