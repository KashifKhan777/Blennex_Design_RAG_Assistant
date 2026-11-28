
import os, re, hashlib, json
from pathlib import Path
import pandas as pd
import gradio as gr
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document
from groq import Groq

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "chroma_db"
BANNED_FILE = ROOT / "banned_words.txt"

COLLECTION_NAME = "blennex_knowledge"
CHUNK_SIZE = 800
OVERLAP = 120
TOP_K = 4
DISTANCE_THRESHOLD = 1.20  # Chroma L2 distance; tune after testing.

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma.get_or_create_collection(name=COLLECTION_NAME)

def load_banned_words():
    if not BANNED_FILE.exists():
        return []
    return [x.strip().lower() for x in BANNED_FILE.read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.strip().startswith("#")]

def contains_banned(text):
    low = text.lower()
    return any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in load_banned_words())

def load_pdf(path):
    records = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({"text": text, "metadata": {"source_file": path.name, "page_or_row": i, "file_type": "PDF"}})
    return records

def load_docx(path):
    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{"text": text, "metadata": {"source_file": path.name, "page_or_row": "document", "file_type": "DOCX"}}]

def load_text(path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": text, "metadata": {"source_file": path.name, "page_or_row": "document", "file_type": path.suffix.upper().lstrip(".")}}]

def load_csv(path):
    df = pd.read_csv(path)
    records = []
    for idx, row in df.iterrows():
        parts = [f"{col}: {row[col]}" for col in df.columns]
        records.append({"text": " | ".join(parts),
                        "metadata": {"source_file": path.name, "page_or_row": int(idx) + 2, "file_type": "CSV"}})
    return records

def load_file(path):
    ext = path.suffix.lower()
    if ext == ".pdf": return load_pdf(path)
    if ext == ".docx": return load_docx(path)
    if ext in [".txt", ".md"]: return load_text(path)
    if ext == ".csv": return load_csv(path)
    raise ValueError(f"Unsupported file type: {ext}")

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def ingest_files(files):
    if not files:
        return "Please upload at least one PDF, DOCX, TXT/MD, or CSV file.", knowledge_table()

    added = 0
    seen_files = 0
    for f in files:
        path = Path(f)
        file_id = file_hash(path)[:16]
        records = load_file(path)
        seen_files += 1
        for rec in records:
            chunks = chunk_text(rec["text"])
            for j, chunk in enumerate(chunks):
                uid = f"{file_id}_{j}"
                meta = dict(rec["metadata"])
                meta["file_hash"] = file_id
                meta["chunk_index"] = j
                collection.upsert(ids=[uid], documents=[chunk], metadatas=[meta])
                added += 1
    return f"Ingestion complete. Processed {seen_files} file(s) and upserted {added} chunk(s). Duplicate uploads use the same deterministic IDs.", knowledge_table()

def knowledge_table():
    data = collection.get(include=["metadatas"])
    metas = data.get("metadatas") or []
    counts = {}
    for m in metas:
        key = (m.get("source_file",""), m.get("file_type",""))
        counts[key] = counts.get(key, 0) + 1
    rows = [{"File": k[0], "Type": k[1], "Chunks": v} for k, v in sorted(counts.items())]
    return pd.DataFrame(rows, columns=["File","Type","Chunks"])

def retrieve(question):
    q_emb = embedder.encode([question], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=q_emb, n_results=TOP_K, include=["documents","metadatas","distances"])
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    good = []
    for d, m, dist in zip(docs, metas, distances):
        if dist <= DISTANCE_THRESHOLD:
            good.append((d, m, dist))
    return good

SYSTEM_PROMPT = """You are the Blennex Knowledge Assistant.
Answer ONLY from the retrieved context.
Do not use outside knowledge or invent facts.
Keep the answer short and clear.
Cite the source file in the answer, for example: [Source: filename].
If the answer is not supported by the retrieved context, say exactly:
I don't know based on the documents.
"""

def ask_llm(question, retrieved):
    context = "\n\n".join(
        f"[Chunk {i+1} | Source: {m['source_file']} | Page/Row: {m['page_or_row']}]\n{d}"
        for i, (d,m,dist) in enumerate(retrieved)
    )
    prompt = SYSTEM_PROMPT + "\n\nRETRIEVED CONTEXT:\n" + context + "\n\nQUESTION:\n" + question
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "LLM API key is not configured. Add GROQ_API_KEY to the app's environment/Space Secrets."
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        messages=[{"role":"user","content":prompt}],
        temperature=0.1,
        max_tokens=300
    )
    return resp.choices[0].message.content.strip()

def chat(question, history):
    if not question.strip():
        return "", history, "No question entered."
    if contains_banned(question):
        msg = "Sorry, I can't help with that request."
        return "", history + [(question, msg)], "Banned-word filter triggered."
    if collection.count() == 0:
        msg = "The knowledge base is empty. Upload files and click Ingest first."
        return "", history + [(question, msg)], "No documents indexed."
    retrieved = retrieve(question)
    if not retrieved:
        answer = "I don't know based on the documents."
    else:
        answer = ask_llm(question, retrieved)
        if contains_banned(answer):
            answer = "Sorry, I can't provide that response."
    evidence = "\n\n".join(
        f"**Source:** {m['source_file']}  \n**Page/Row:** {m['page_or_row']}  \n**Distance:** {dist:.4f}\n\n{d}"
        for d,m,dist in retrieved
    ) if retrieved else "No sufficiently similar chunks were found."
    return "", history + [(question, answer)], evidence

with gr.Blocks(title="Blennex Knowledge Assistant") as demo:
    gr.Markdown("# Blennex Knowledge Assistant\nRAG assistant grounded only in the client-safe Blennex knowledge base.")
    with gr.Row():
        with gr.Column():
            upload = gr.File(file_count="multiple", file_types=[".pdf",".docx",".txt",".md",".csv"], label="Upload Knowledge Files")
            ingest = gr.Button("Ingest Files", variant="primary")
            status = gr.Textbox(label="Ingestion Status", interactive=False)
        with gr.Column():
            table = gr.Dataframe(value=knowledge_table(), label="Knowledge Base", interactive=False)
    gr.Markdown("## Ask the Blennex Knowledge Base")
    chatbot = gr.Chatbot(label="Chat", type="tuples")
    question = gr.Textbox(label="Question", placeholder="e.g. What industries does Blennex focus on?")
    ask = gr.Button("Ask")
    retrieved = gr.Markdown("Retrieved chunks will appear here.", label="Retrieved Chunks")
    ingest.click(ingest_files, inputs=upload, outputs=[status, table])
    ask.click(chat, inputs=[question, chatbot], outputs=[question, chatbot, retrieved])

if __name__ == "__main__":
    demo.launch()
