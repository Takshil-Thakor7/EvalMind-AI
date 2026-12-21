
import hashlib
import io
from pathlib import Path

import chromadb
import streamlit as st
from pypdf import PdfReader


# ---------- APP CONFIGURATION ----------

st.set_page_config(
    page_title="EvalMind AI",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 EvalMind AI")
st.subheader("Generative AI Feedback & Evaluation")

st.write(
    "Upload documents, create embeddings, "
    "and search for relevant information."
)


# ---------- LOAD DATABASE ----------

@st.cache_resource
def load_vector_database():
    Path("./chroma_db").mkdir(exist_ok=True)

    client = chromadb.PersistentClient(path="./chroma_db")

    collection = client.get_or_create_collection(
        name="evalmind_documents",
        metadata={"hnsw:space": "cosine"},
    )

    return collection


# Import PyTorch-dependent libraries only when needed.
# This allows the interface to open even if model loading fails.

@st.cache_resource
def load_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


# ---------- DOCUMENT PROCESSING ----------

def extract_text(file):
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file.getvalue()))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return file.getvalue().decode(
        "utf-8",
        errors="replace",
    )


def split_into_chunks(text, chunk_size=800, overlap=120):
    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


# ---------- UPLOAD DOCUMENT ----------

uploaded_file = st.file_uploader(
    "Upload a PDF or TXT document",
    type=["pdf", "txt"],
)

if uploaded_file is not None:
    try:
        extracted_text = extract_text(uploaded_file)
        chunks = split_into_chunks(extracted_text)

        if not chunks:
            st.warning(
                "No readable text found. "
                "Scanned PDFs may require OCR."
            )

        else:
            st.success("Document extracted successfully.")

            col1, col2 = st.columns(2)

            col1.metric(
                "Characters extracted",
                f"{len(extracted_text):,}",
            )
            col2.metric("Chunks created", len(chunks))

            with st.expander("Preview extracted text"):
                st.text(extracted_text[:3000])

            with st.expander("Preview document chunks"):
                for i, chunk in enumerate(chunks[:5], start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.write(chunk)

            # Stable document ID based on filename
            document_id = hashlib.sha256(
                uploaded_file.name.encode("utf-8")
            ).hexdigest()[:16]

            content_hash = hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest()

            st.session_state["chunks"] = chunks
            st.session_state["source"] = uploaded_file.name

            # ---------- CREATE EMBEDDINGS ----------

            if st.button(
                "Create Embeddings & Index Document",
                type="primary",
            ):
                try:
                    with st.spinner(
                        "Loading model and indexing document..."
                    ):
                        model = load_embedding_model()
                        collection = load_vector_database()

                        vectors = model.encode(
                            chunks,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        ).tolist()

                        # Replace old chunks for this filename.
                        collection.delete(
                            where={"source": uploaded_file.name}
                        )

                        ids = [
                            f"{document_id}-{content_hash[:16]}-{i}"
                            for i in range(len(chunks))
                        ]

                        metadata = [
                            {
                                "source": uploaded_file.name,
                                "document_id": document_id,
                                "chunk_index": i,
                                "content_hash": content_hash,
                            }
                            for i in range(len(chunks))
                        ]

                        collection.upsert(
                            ids=ids,
                            documents=chunks,
                            embeddings=vectors,
                            metadatas=metadata,
                        )

                    st.success(
                        f"Successfully indexed {len(chunks)} chunks!"
                    )

                except Exception as error:
                    st.error(
                        f"Embedding/indexing failed: {error}"
                    )
                    st.info(
                        "If the error mentions torch, PyTorch, "
                        "or DLL loading, follow the installation "
                        "fix below."
                    )

    except Exception as error:
        st.error(f"Document processing failed: {error}")


# ---------- SEMANTIC SEARCH ----------

st.divider()
st.header("🔎 Search Your Knowledge Base")

question = st.text_input(
    "Enter your search question",
    placeholder="Example: What is machine learning?",
)

if st.button("Search Documents"):
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            collection = load_vector_database()

            if collection.count() == 0:
                st.warning(
                    "No indexed documents found. "
                    "Upload a document and create embeddings first."
                )

            else:
                with st.spinner("Searching documents..."):
                    model = load_embedding_model()

                    query_vector = model.encode(
                        question,
                        normalize_embeddings=True,
                    ).tolist()

                    result = collection.query(
                        query_embeddings=[query_vector],
                        n_results=min(3, collection.count()),
                        include=[
                            "documents",
                            "metadatas",
                            "distances",
                        ],
                    )

                st.subheader("Most Relevant Passages")

                documents = result["documents"][0] or []
                metadatas = result["metadatas"][0] or []
                distances = result["distances"][0] or []

                if not documents:
                    st.info("No matching passages were found.")

                for i, (doc, metadata, distance) in enumerate(
                    zip(documents, metadatas, distances),
                    start=1,
                ):
                    similarity = max(
                        0.0,
                        min(1.0, 1.0 - float(distance)),
                    )

                    with st.container(border=True):
                        st.markdown(f"### Result {i}")
                        st.write(doc)

                        st.caption(
                            f"Source: {metadata['source']} | "
                            f"Chunk: {metadata['chunk_index'] + 1}"
                        )

                        st.progress(similarity)
                        st.write(
                            f"Cosine similarity: {similarity:.3f}"
                        )

        except Exception as error:
            st.error(f"Search failed: {error}")


# ---------- DATABASE STATUS ----------

st.divider()
st.subheader("📊 Knowledge Base Status")

try:
    collection = load_vector_database()

    col1, col2 = st.columns(2)
    col1.metric("Indexed chunks", collection.count())
    col2.metric("Storage", "ChromaDB")

except Exception as error:
    st.warning(f"Database status unavailable: {error}")
