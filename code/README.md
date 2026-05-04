# HackerRank Orchestrate — Support Triage Agent

A terminal-based multi-domain support triage agent for **HackerRank**, **Claude**, and **Visa** support tickets.

## Architecture

```
support_tickets.csv
       │
       ▼
  [ Retriever ]  ←  BM25 keyword search over local corpus (data/)
       │               Top-5 relevant chunks per ticket
       ▼
   [ Agent ]     ←  LLM structured output (JSON) via any OpenAI-compatible API
       │               Classifies: status, product_area, response,
       │                           justification, request_type
       ▼
  output.csv
```

- **Retrieval**: `rank_bm25` — lightweight, no embeddings needed, fully local
- **Inference**: Any OpenAI-compatible endpoint (Groq, OpenRouter, OpenAI, etc.) via env vars
- **Output format**: Structured JSON parsed into CSV columns
- **Resume/cache**: Skips already-successful rows on re-run (safe to interrupt)

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` (already gitignored) and fill in your values:

```env
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=gsk_...
OPENAI_MODEL_NAME=llama-3.3-70b-versatile
```

Works with any OpenAI-compatible provider — just change the base URL and model name.

## Running the Agent

From the `code/` directory:

```bash
python main.py
```

The agent will:
1. Build BM25 indexes from the `data/` corpus
2. Process each ticket in `support_tickets/support_tickets.csv`
3. Skip tickets already successfully processed (resume support)
4. Write predictions to `support_tickets/output.csv`
5. Print a live per-ticket status and a final summary

## Output Schema

| Column          | Allowed Values                                          |
|-----------------|---------------------------------------------------------|
| `status`        | `replied`, `escalated`                                  |
| `product_area`  | Most relevant support category / domain area            |
| `response`      | User-facing answer grounded in the provided corpus      |
| `justification` | Concise explanation of the routing/answering decision   |
| `request_type`  | `product_issue`, `feature_request`, `bug`, `invalid`    |
