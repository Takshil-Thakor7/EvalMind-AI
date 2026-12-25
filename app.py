
import hashlib
import io
import requests
import streamlit as st
import chromadb

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# -----------------------------
# 1. APP CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="EvalMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 EvalMind AI")
st.subheader("Generative AI Feedback & Evaluation Platform")

st.write(
    "Upload your documents, ask questions, and receive answers "
    "generated from your own documents using RAG."
)

OLLAMA_URL = "http://localhost:11434"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "evalmind_documents"


# -----------------------------
# 2. LOAD CHROMADB
# -----------------------------

@st.cache_resource
def load_vector_database():
    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


# -----------------------------
# 3. LOAD EMBEDDING MODEL
# -----------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


# -----------------------------
# 4. EXTRACT DOCUMENT TEXT
# -----------------------------

def extract_text(uploaded_file):
    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))

        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")

        text = "\n".join(pages)

    elif file_name.endswith(".txt"):
        text = file_bytes.decode("utf-8", errors="replace")

    else:
        raise ValueError("Only PDF and TXT files are supported.")

    if not text.strip():
        raise ValueError(
            "No readable text was found. If this is a scanned PDF, "
            "you may need OCR."
        )

    return text


# -----------------------------
# 5. SPLIT TEXT INTO CHUNKS
# -----------------------------

def split_into_chunks(text, chunk_size=800, overlap=120):
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end == len(words):
            break

        start += step

    return chunks


# -----------------------------
# 6. CREATE DOCUMENT EMBEDDINGS
# -----------------------------

def index_document(uploaded_file, collection, embedding_model):
    text = extract_text(uploaded_file)
    chunks = split_into_chunks(text)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    embeddings = embedding_model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # Stable IDs for each chunk of this document.
    ids = [
        hashlib.sha256(
            f"{uploaded_file.name}:{file_hash}:{i}".encode("utf-8")
        ).hexdigest()
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "source": uploaded_file.name,
            "document_id": file_hash,
            "chunk_index": i,
            "content_hash": file_hash
        }
        for i in range(len(chunks))
    ]

    # Remove the previous version of this filename.
    collection.delete(
        where={"source": uploaded_file.name}
    )

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(chunks)


# -----------------------------
# 7. RETRIEVE RELEVANT PASSAGES
# -----------------------------

def retrieve_context(question, collection, embedding_model, top_k=4):
    if collection.count() == 0:
        return []

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        show_progress_bar=False
    )[0]

    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    passages = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for i, document in enumerate(documents):
        metadata = metadatas[i]
        distance = distances[i]

        # Approximate similarity based on cosine distance.
        similarity = max(0.0, min(1.0, 1.0 - distance))

        passages.append({
            "text": document,
            "source": metadata.get("source", "Unknown"),
            "chunk_index": metadata.get("chunk_index", -1),
            "similarity": similarity
        })

    return passages


# -----------------------------
# 8. GENERATE ANSWER WITH OLLAMA
# -----------------------------

def generate_answer(question, passages, model_name):
    if not passages:
        return (
            "I could not find any indexed document passages. "
            "Please upload and index a document first."
        )

    context_parts = []

    for i, passage in enumerate(passages, start=1):
        context_parts.append(
            f"[{i}] Source: {passage['source']}, "
            f"chunk: {passage['chunk_index']}\n"
            f"{passage['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are EvalMind AI, a document question-answering assistant.

Answer the user's question using ONLY the document context below.

Rules:
1. Do not invent facts that are not supported by the context.
2. If the context does not contain the answer, clearly say:
   "I could not find enough information in the uploaded documents."
3. Cite supporting passages using their reference numbers, such as [1] or [2].
4. Explain your answer in clear, simple language.
5. Distinguish facts from any uncertainty.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
    f"{OLLAMA_URL}/api/chat",
    json={
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "num_ctx": 2048,
            "num_predict": 256
        }
    },
    timeout=(10, 600)
)

    response.raise_for_status()

    data = response.json()
    answer = data.get("message", {}).get("content", "").strip()

    if not answer:
        raise ValueError("Ollama returned an empty answer.")

    return answer


# -----------------------------
# 9. SIDEBAR SETTINGS
# -----------------------------

st.sidebar.header("⚙️ Settings")

model_name = st.sidebar.text_input(
    "Ollama model",
    value="llama3.2:1b",
    help="Enter the exact model name shown by the ollama list command."
)

top_k = st.sidebar.slider(
    "Number of retrieved passages",
    #min_value=1,
    #max_value=8,
    value=2
)

st.sidebar.caption(
    "Ollama runs the language model locally. "
    "The embedding model is used for semantic retrieval."
)


# -----------------------------
# 10. DOCUMENT UPLOAD AND INDEXING
# -----------------------------

st.header("📄 Document Upload")

uploaded_file = st.file_uploader(
    "Upload a PDF or TXT document",
    type=["pdf", "txt"]
)

try:
    client, collection = load_vector_database()
except Exception as e:
    st.error(f"Could not initialize ChromaDB: {e}")
    st.stop()

if uploaded_file is not None:
    st.info(f"Selected document: {uploaded_file.name}")

    if st.button("Create Embeddings & Index Document", type="primary"):
        try:
            with st.spinner("Loading the embedding model..."):
                embedding_model = load_embedding_model()

            with st.spinner("Extracting text and indexing document..."):
                chunk_count = index_document(
                    uploaded_file,
                    collection,
                    embedding_model
                )

            st.success(
                f"Successfully indexed {chunk_count} chunks "
                f"from {uploaded_file.name}."
            )

        except Exception as e:
            st.error(f"Document indexing failed: {e}")


# -----------------------------
# 11. DATABASE STATUS
# -----------------------------

st.divider()
st.header("📊 Knowledge Base")

col1, col2 = st.columns(2)

col1.metric("Indexed chunks", collection.count())
col2.metric("Embedding model", EMBEDDING_MODEL_NAME)

if collection.count() == 0:
    st.warning(
        "Your knowledge base is empty. Upload a document and click "
        "'Create Embeddings & Index Document' before asking questions."
    )


# -----------------------------
# 12. CHAT INTERFACE
# -----------------------------

st.divider()
st.header("💬 Ask Your Documents")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if st.button("Clear Chat History"):
    st.session_state.chat_history = []
    st.rerun()

# Render previous messages.
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            saved_passages = message.get("passages", [])

            if saved_passages:
                with st.expander("View retrieved source passages"):
                    for i, passage in enumerate(saved_passages, start=1):
                        st.markdown(
                            f"**[{i}] {passage['source']} — "
                            f"Chunk {passage['chunk_index']}**"
                        )
                        st.caption(
                            f"Cosine similarity estimate: "
                            f"{passage['similarity']:.3f}"
                        )
                        st.write(passage["text"])

question = st.chat_input(
    "Ask a question about your indexed documents..."
)

if question:
    if collection.count() == 0:
        st.warning("Please index a document before asking a question.")

    elif not model_name.strip():
        st.error("Enter a valid Ollama model name in the sidebar.")

    else:
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        try:
            with st.spinner("Retrieving relevant passages..."):
                embedding_model = load_embedding_model()

                passages = retrieve_context(
                    question,
                    collection,
                    embedding_model,
                    top_k=top_k
                )

            with st.spinner("Generating answer with Ollama..."):
                answer = generate_answer(
                    question,
                    passages,
                    model_name.strip()
                )

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "passages": passages
            })

        except requests.exceptions.ConnectionError:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    "I could not connect to Ollama. Please open the "
                    "Ollama application and check that the local server "
                    "is available at http://localhost:11434."
                ),
                "passages": []
            })

        except requests.exceptions.Timeout:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    "Ollama took too long to respond. Try a smaller "
                    "model or ask a shorter question."
                ),
                "passages": []
            })

        except Exception as e:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"An error occurred: {e}",
                "passages": []
            })

        st.rerun()
