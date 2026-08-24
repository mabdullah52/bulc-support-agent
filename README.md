# BULC Student Support Agent

A RAG-powered support agent that answers student questions from Bahria University Lahore Campus's official Student Handbook — and knows when *not* to answer, escalating to a human instead of guessing.

## The Problem

Student support staff answer the same handbook questions repeatedly — attendance rules, fee refund timelines, scholarship eligibility, academic misconduct penalties. Most of these have exact, unambiguous answers already written down in official policy documents that students rarely read in full.

## The Solution

1. Student asks a question in plain language
2. The question is matched against the handbook using TF-IDF retrieval (no external embedding model download required)
3. If no relevant content is found (confidence too low), the question is escalated to staff immediately — the system never guesses
4. If relevant content is found, an LLM (Groq) answers **strictly from that retrieved content** — and is explicitly instructed to say so if it can't answer confidently from what was retrieved
5. Escalated questions are logged for staff follow-up

## Why the Escalation Logic Matters

This is the difference between a support agent and a generic chatbot demo: a system that confidently answers everything, including things it doesn't actually know, is worse than useless in a support context — it erodes trust and can give students wrong information about fees, deadlines, or academic penalties. This system is deliberately designed to fail safe: **when in doubt, it says so and hands off to a human**, both at the retrieval stage and the LLM stage.

## Architecture

```
Student question
  → TF-IDF similarity search against handbook chunks
  → Confidence check (below threshold? → escalate immediately)
  → LLM (Groq) answers from retrieved context only
  → LLM signals it can't answer? → escalate instead of guessing
  → Otherwise: return grounded answer
```

## Tech Stack

- **FastAPI** — backend API
- **scikit-learn (TF-IDF)** — retrieval, deliberately chosen over neural embeddings for this bounded-document use case: no model download, fast startup, fully deterministic
- **Groq API** — LLM inference for answer generation
- **Vanilla HTML/JS** — simple chat frontend, no framework needed

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add the source document
The handbook content is already included at `data/handbook_source.txt` (summarized from Bahria University's official public Student Handbook). To use a different or updated document, replace this file with your own plain-text content.

### 3. Build the retrieval index
```bash
python app/ingest.py
```
Re-run this any time the source document changes.

### 4. Set your Groq API key
```bash
export GROQ_API_KEY=your_real_key_here
```

### 5. Run the server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 6. Open the chat UI
Visit `http://localhost:8000` in your browser.

## Testing Notes

The retrieval and escalation logic have been verified directly:
- In-scope questions (e.g. "What is the minimum attendance requirement?") correctly retrieve the relevant handbook section with high relative confidence
- Out-of-scope questions (e.g. unrelated small talk) correctly score near-zero similarity and escalate immediately, without even calling the LLM
- Network or API failures during the LLM call are caught and escalated gracefully rather than crashing the server

## Extending This

- Swap `data/handbook_source.txt` for any other policy/FAQ document to repurpose this for a different organization
- Wire `log_escalation()` to an email, Slack webhook, or n8n workflow to route escalated questions to real staff automatically
- Swap TF-IDF for neural embeddings (sentence-transformers + ChromaDB) if the document set grows large enough that semantic matching outperforms keyword-based retrieval

## License

MIT — free to use, adapt, and build on.

---

Built by [Abdullah Asim](https://github.com/mabdullah52) — Web Administrator Intern at Bahria University Lahore Campus, final-year CS student building practical AI and automation systems.
