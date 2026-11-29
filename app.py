import os
import re
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
import chromadb
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from groq import Groq

# ============================================================
# 1. APP CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Blennex Design RAG Assistant",
    page_icon="🧠",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
BANNED_WORDS_PATH = BASE_DIR / "banned_words.txt"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "blennex_knowledge"
CHUNK_SIZE = 800
OVERLAP = 120
TOP_K = 4
DISTANCE_THRESHOLD = 1.20


# ============================================================
# 2. LOADERS
# ============================================================

def load_pdf(path):
    records = []
    reader = PdfReader(str(path))

    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({
                "text": text,
                "metadata": {
                    "source_file": path.name,
                    "page_or_row": page_no,
                    "file_type": "PDF",
                },
            })

    return records


def load_docx(path):
    doc = Document(str(path))
    text = "\n".join(
        p.text for p in doc.paragraphs
        if p.text.strip()
    )

    return [{
        "text": text,
        "metadata": {
            "source_file": path.name,
            "page_or_row": "document",
            "file_type": "DOCX",
        },
    }]


def load_text(path):
    text = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    return [{
        "text": text,
        "metadata": {
            "source_file": path.name,
            "page_or_row": "document",
            "file_type": path.suffix.upper().lstrip("."),
        },
    }]


def load_csv(path):
    df = pd.read_csv(path)
    records = []

    for idx, row in df.iterrows():
        text = " | ".join(
            f"{col}: {row[col]}"
            for col in df.columns
        )

        records.append({
            "text": text,
            "metadata": {
                "source_file": path.name,
                "page_or_row": int(idx) + 2,
                "file_type": "CSV",
            },
        })

    return records


def load_file(path):
    ext = path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(path)

    if ext == ".docx":
        return load_docx(path)

    if ext in [".txt", ".md"]:
        return load_text(path)

    if ext == ".csv":
        return load_csv(path)

    raise ValueError(f"Unsupported file type: {ext}")


# ============================================================
# 3. CHUNKING
# ============================================================

def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    text = clean_text(text)

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# ============================================================
# 4. CACHED EMBEDDING MODEL + CHROMADB
# ============================================================

@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ============================================================
# 5. BANNED WORDS
# ============================================================

def load_banned_words():
    if not BANNED_WORDS_PATH.exists():
        return []

    words = []

    for line in BANNED_WORDS_PATH.read_text(
        encoding="utf-8",
        errors="ignore"
    ).splitlines():
        line = line.strip().lower()

        if line and not line.startswith("#"):
            words.append(line)

    return words


def contains_banned_word(text):
    text_lower = text.lower()

    for word in load_banned_words():
        if re.search(r"\b" + re.escape(word) + r"\b", text_lower):
            return True

    return False


# ============================================================
# 6. FILE HASH / DUPLICATE PROTECTION
# ============================================================

def calculate_file_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def make_chunk_id(file_hash, source_file, chunk_index):
    safe_source = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        source_file
    )

    return f"{file_hash[:16]}_{safe_source}_{chunk_index}"


# ============================================================
# 7. INGESTION
# ============================================================

def ingest_file(path):
    records = load_file(path)

    chunked_records = []

    for record in records:
        chunks = chunk_text(record["text"])

        for chunk_index, chunk in enumerate(chunks):
            metadata = dict(record["metadata"])
            metadata["chunk_index"] = chunk_index

            chunked_records.append({
                "text": chunk,
                "metadata": metadata,
            })

    if not chunked_records:
        return 0

    embedder = get_embedder()
    collection = get_collection()

    texts = [item["text"] for item in chunked_records]

    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    file_hash = calculate_file_hash(path)

    ids = []
    documents = []
    metadatas = []
    vectors = []

    for item, vector in zip(chunked_records, embeddings):
        source_file = item["metadata"]["source_file"]
        chunk_index = item["metadata"]["chunk_index"]

        ids.append(
            make_chunk_id(
                file_hash,
                source_file,
                chunk_index
            )
        )

        documents.append(item["text"])
        metadatas.append(item["metadata"])
        vectors.append(vector.tolist())

    # upsert is safe because IDs are deterministic.
    # Re-ingesting the same file updates the same records
    # instead of creating duplicates.
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=vectors,
    )

    return len(ids)


def ingest_all_data_files():
    results = []

    for path in sorted(DATA_DIR.iterdir()):
        if path.suffix.lower() in [
            ".pdf", ".docx", ".txt", ".md", ".csv"
        ]:
            try:
                count = ingest_file(path)
                results.append(
                    f"{path.name}: {count} chunks"
                )
            except Exception as e:
                results.append(
                    f"{path.name}: ERROR — {e}"
                )

    return results


# ============================================================
# 8. RETRIEVAL
# ============================================================

def retrieve(question):
    embedder = get_embedder()
    collection = get_collection()

    q_embedding = embedder.encode(
        [question],
        normalize_embeddings=True,
    ).tolist()

    if collection.count() == 0:
        return []

    n_results = min(TOP_K, collection.count())

    result = collection.query(
        query_embeddings=q_embedding,
        n_results=n_results,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved = []

    for doc, meta, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        if distance <= DISTANCE_THRESHOLD:
            retrieved.append(
                (doc, meta, distance)
            )

    return retrieved


# ============================================================
# 9. SYSTEM PROMPT + GROQ
# ============================================================

SYSTEM_PROMPT = """You are the Blennex Knowledge Assistant.

Answer ONLY using the retrieved context.
Do not use outside knowledge.
Do not invent facts.
Keep the answer short and clear.
Cite the source file, for example: [Source: filename].

If the answer is not supported by the retrieved context, say exactly:
I don't know based on the documents.
"""


def build_context(retrieved):
    return "\n\n".join(
        f"[Source: {meta['source_file']} | "
        f"Page/Row: {meta['page_or_row']}]\n{doc}"
        for doc, meta, distance in retrieved
    )


def answer_with_groq(question, retrieved):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return "Groq API key is not configured."

    client = Groq(api_key=api_key)

    prompt = f"""RETRIEVED CONTEXT:

{build_context(retrieved)}

QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.1,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()


# ============================================================
# 10. STREAMLIT UI
# ============================================================

st.title("🧠 Blennex Design RAG Assistant")
st.caption(
    "A Retrieval-Augmented Generation assistant grounded only "
    "in the supplied Blennex knowledge base."
)

with st.sidebar:
    st.header("Knowledge Base")

    uploaded_file = st.file_uploader(
        "Upload a knowledge file",
        type=["pdf", "docx", "txt", "md", "csv"],
    )

    if st.button(
        "📥 Ingest Uploaded File",
        use_container_width=True,
    ):
        if uploaded_file is None:
            st.warning("Please select a file first.")
        else:
            target = DATA_DIR / uploaded_file.name

            with open(target, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                chunks = ingest_file(target)
                st.success(
                    f"Ingested {uploaded_file.name} "
                    f"({chunks} chunks)."
                )
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()

    if st.button(
        "🔄 Ingest All Data Files",
        use_container_width=True,
    ):
        with st.spinner("Loading, chunking and embedding documents..."):
            results = ingest_all_data_files()

        for result in results:
            st.write(result)

    st.divider()

    st.write("**Pipeline**")
    st.write(
        "Load → Chunk → Embed → ChromaDB → "
        "Retrieve → Prompt → Groq → Banned-word check"
    )

# ------------------------------------------------------------
# Knowledge-base table
# ------------------------------------------------------------

st.subheader("📚 Knowledge Base")

collection = get_collection()

try:
    count = collection.count()
except Exception:
    count = 0

st.metric("Stored chunks", count)

files_in_data = [
    p for p in sorted(DATA_DIR.iterdir())
    if p.suffix.lower() in [
        ".pdf", ".docx", ".txt", ".md", ".csv"
    ]
]

if files_in_data:
    table_rows = []

    for p in files_in_data:
        table_rows.append({
            "File": p.name,
            "Type": p.suffix.upper().replace(".", ""),
            "Size (KB)": round(
                p.stat().st_size / 1024,
                1
            ),
        })

    st.dataframe(
        pd.DataFrame(table_rows),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No knowledge-base files found yet.")

# ------------------------------------------------------------
# Chat
# ------------------------------------------------------------

st.subheader("💬 Ask the Blennex Assistant")

question = st.text_input(
    "Ask a question about Blennex",
    placeholder="Example: What services does Blennex Design provide?",
)

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")

    elif contains_banned_word(question):
        st.warning(
            "Sorry, I can't help with that request."
        )

    else:
        with st.spinner("Searching the knowledge base..."):
            retrieved = retrieve(question)

        if not retrieved:
            answer = "I don't know based on the documents."

        else:
            with st.spinner("Generating grounded answer..."):
                answer = answer_with_groq(
                    question,
                    retrieved
                )

            if contains_banned_word(answer):
                answer = (
                    "Sorry, I can't provide that response."
                )

        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### Retrieved Chunks")

        if retrieved:
            for i, (doc, meta, distance) in enumerate(
                retrieved,
                start=1
            ):
                with st.expander(
                    f"Chunk {i} — {meta['source_file']} "
                    f"(Page/Row: {meta['page_or_row']})"
                ):
                    st.write(
                        f"**Source:** {meta['source_file']}"
                    )
                    st.write(
                        f"**Page/Row:** {meta['page_or_row']}"
                    )
                    st.write(
                        f"**Similarity distance:** "
                        f"{distance:.4f}"
                    )
                    st.write(doc)

        else:
            st.info(
                "No sufficiently similar chunks were found."
            )
