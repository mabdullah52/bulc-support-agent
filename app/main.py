"""
BULC Student Support Agent - FastAPI backend.

Flow:
1. Receive a student question.
2. Vectorize the question and retrieve the most relevant handbook chunks via TF-IDF cosine similarity.
3. If retrieval confidence is too low, skip the LLM and escalate immediately.
4. Otherwise, ask the LLM (Groq) to answer strictly from the retrieved context.
5. If the LLM itself signals it can't answer from the context, escalate instead of guessing.
6. Escalated questions are logged (and can be wired to an email/webhook/n8n flow).
"""
import os
import json
import pickle
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
import httpx

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "index.pkl")
ESCALATION_LOG = os.path.join(os.path.dirname(__file__), "..", "escalations.jsonl")

# Minimum cosine similarity to the best-matching chunk before we trust it
# enough to let the LLM attempt an answer. Below this, escalate directly.
MIN_TRUSTED_SIMILARITY = 0.12

app = FastAPI(title="BULC Student Support Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open(INDEX_PATH, "rb") as f:
    _index = pickle.load(f)
    VECTORIZER = _index["vectorizer"]
    MATRIX = _index["matrix"]
    CHUNKS = _index["chunks"]


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    escalated: bool
    sources: list[str] = []


def log_escalation(question: str, reason: str):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "reason": reason,
    }
    with open(ESCALATION_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def retrieve(question: str, top_k: int = 3):
    q_vec = VECTORIZER.transform([question])
    sims = cosine_similarity(q_vec, MATRIX)[0]
    ranked_idx = sims.argsort()[::-1][:top_k]
    top_chunks = [CHUNKS[i] for i in ranked_idx]
    top_score = float(sims[ranked_idx[0]]) if len(ranked_idx) else 0.0
    return top_chunks, top_score


async def ask_groq(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    system_prompt = (
        "You are a helpful student support assistant for Bahria University Lahore Campus (BULC). "
        "Answer the student's question using ONLY the context provided below. "
        "Write in plain prose sentences or a simple dash-separated list - do NOT use markdown tables, "
        "pipe characters, or heavy formatting, since the answer is displayed in a plain chat bubble. "
        "If the context does not contain enough information to answer confidently, "
        "respond with exactly: CANNOT_ANSWER_FROM_CONTEXT\n\n"
        f"CONTEXT:\n{context}"
    )

    try:
        async with httpx.AsyncClient(timeout=20.0) as http_client:
            resp = await http_client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": GROQ_MODEL,
                    "reasoning_effort": "low",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                },
            )
            data = resp.json()
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        # Network failure, bad API key, rate limit, malformed response, etc.
        # Fail safe by escalating rather than crashing or guessing.
        print(f"Groq call failed: {e}")
        return "CANNOT_ANSWER_FROM_CONTEXT"


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    top_chunks, top_score = retrieve(req.question)

    if not top_chunks or top_score < MIN_TRUSTED_SIMILARITY:
        log_escalation(req.question, "low_retrieval_confidence")
        return ChatResponse(
            answer=(
                "I couldn't find a confident answer to that in the student handbook. "
                "I've flagged this question for a staff member to follow up with you directly."
            ),
            escalated=True,
        )

    answer = await ask_groq(req.question, top_chunks)

    if "CANNOT_ANSWER_FROM_CONTEXT" in answer:
        log_escalation(req.question, "llm_declined")
        return ChatResponse(
            answer=(
                "That's outside what I can confidently answer from the handbook. "
                "I've flagged this for a staff member to follow up with you directly."
            ),
            escalated=True,
        )

    return ChatResponse(answer=answer, escalated=False, sources=top_chunks[:2])


@app.get("/health")
async def health():
    return {"status": "ok"}


# Serve the simple chat frontend
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "static"), html=True), name="static")