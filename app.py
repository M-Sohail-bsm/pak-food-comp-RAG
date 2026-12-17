"""RAG chatbot over the Food Composition Table for Pakistan (Groq + FAISS)."""
import glob
import math
import os
import re
import threading
from collections import Counter

import faiss
import gradio as gr
import numpy as np
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

APP_DIR = os.path.dirname(os.path.abspath(__file__))
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small, CPU-only, no API cost
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TOP_K = 6
CHUNK_CHARS = 1500
HEADER_LINES = 6   # repeated on every chunk so column names stay with the numbers

state = {"ready": False, "status": "Starting up...", "chunks": [],
         "tokens": [], "idf": {}, "index": None, "embedder": None}


def find_pdf():
    path = os.getenv("PDF_PATH")
    if path:
        return path
    pdfs = sorted(glob.glob(os.path.join(APP_DIR, "*.pdf")))
    if not pdfs:
        raise FileNotFoundError("No PDF found. Put the food table PDF next to app.py.")
    return pdfs[0]


def tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())
    # crude singular form so "lentils" matches "lentil"
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if len(w) > 2}


def load_chunks(path):
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            text = page.extract_text() or ""
        lines = [re.sub(r"[ \t]{2,}", "  ", l.strip()) for l in text.splitlines() if l.strip()]
        if not lines:
            continue
        header, body = lines[:HEADER_LINES], lines[HEADER_LINES:]
        prefix = f"[PDF page {page_no}]\n" + "\n".join(header)
        block, size = [], 0
        for line in body:
            if block and size + len(line) > CHUNK_CHARS:
                chunks.append(prefix + "\n" + "\n".join(block))
                block = block[-2:]   # small overlap
                size = sum(map(len, block))
            block.append(line)
            size += len(line)
        chunks.append(prefix + "\n" + "\n".join(block))
    if not chunks:
        raise ValueError("No text found in the PDF. It is probably scanned; run OCR on it first.")
    return chunks


def build_index():
    """Runs once at startup, in the background so Render sees an open port quickly."""
    try:
        state["status"] = "Reading the PDF..."
        chunks = load_chunks(find_pdf())
        state["status"] = f"Creating embeddings for {len(chunks)} chunks..."
        embedder = TextEmbedding(EMBED_MODEL, threads=1)
        vectors = np.array(list(embedder.embed(chunks, batch_size=8)), dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        tokens = [tokenize(c) for c in chunks]
        counts = Counter(t for doc in tokens for t in doc)
        idf = {t: math.log(1 + len(chunks) / n) for t, n in counts.items()}

        state.update(chunks=chunks, tokens=tokens, idf=idf, index=index,
                     embedder=embedder, ready=True, status="Ready")
        print(f"Index ready: {len(chunks)} chunks")
    except Exception as exc:
        state["status"] = f"Startup failed: {exc}"
        print(state["status"])


def retrieve(query):
    """Hybrid search: FAISS similarity plus exact food-name word matching."""
    vec = np.array(list(state["embedder"].query_embed(query)), dtype="float32")
    faiss.normalize_L2(vec)
    scores, ids = state["index"].search(vec, len(state["chunks"]))
    q = tokenize(query)
    total = sum(state["idf"].get(t, 0) for t in q) or 1
    ranked = []
    for score, i in zip(scores[0], ids[0]):
        overlap = sum(state["idf"].get(t, 0) for t in q & state["tokens"][i]) / total
        ranked.append((float(score) + 0.5 * overlap, i))
    ranked.sort(reverse=True)
    return [state["chunks"][i] for _, i in ranked[:TOP_K]]


SYSTEM_PROMPT = """You answer questions using ONLY the excerpts from the Food Composition \
Table for Pakistan given to you.
- Quote values exactly, with units and the basis (usually per 100 g), and cite the PDF page.
- Match each number to its column using the header. If the columns are unclear, say so.
- Never invent values. If the excerpts do not contain the answer, say it was not found.
- For rankings like "highest in iron", say the answer covers only the retrieved excerpts.
- You may do simple calculations (e.g. scaling to 250 g); show them.
- Reply in the language of the question."""


def ask_groq(client, messages, max_tokens):
    extra = {"reasoning_effort": "low"} if "gpt-oss" in GROQ_MODEL else {}
    reply = client.chat.completions.create(
        model=GROQ_MODEL, messages=messages, temperature=0.1,
        max_completion_tokens=max_tokens, **extra)
    return reply.choices[0].message.content


def answer(message, history):
    if not state["ready"]:
        return f"Please wait and try again. Status: {state['status']}"
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return "GROQ_API_KEY is not set."
    try:
        client = Groq(api_key=key)
        # Turn follow-ups, Urdu and local food names into a good English search query
        previous = [m["content"] for m in history if m["role"] == "user"][-2:]
        search = ask_groq(client, [{"role": "user", "content":
            "Rewrite the last question as a short English search query for a Pakistani food "
            "composition table. Include both English and local food names. Output only the query.\n"
            f"Earlier questions: {previous}\nLast question: {message}"}], 400) or message
        context = "\n\n---\n\n".join(retrieve(f"{message} {search}"))
        return ask_groq(client, [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n{context}\n\nQuestion: {message}"},
        ], 1500)
    except Exception as exc:
        return f"Groq request failed (free-tier limit or bad key/model?): {exc}"


demo = gr.ChatInterface(
    answer,
    type="messages",
    title="Pakistan Food Composition Assistant",
    description="Ask about calories, protein, vitamins and minerals in Pakistani foods.",
    examples=["How much protein is in 100 g of chickpeas?",
              "Compare the iron in spinach and fenugreek leaves",
              "دال مسور میں کتنی کیلوریز ہیں؟"],
    cache_examples=False,
)

if __name__ == "__main__":
    threading.Thread(target=build_index, daemon=True).start()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share="COLAB_RELEASE_TAG" in os.environ,   # public link on Colab
    )
