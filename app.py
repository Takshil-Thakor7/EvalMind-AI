
import io
import streamlit as st
from pypdf import PdfReader

st.set_page_config(
    page_title="EvalMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 EvalMind AI")
st.subheader("Generative AI Feedback & Evaluation")

st.write(
    "Upload your documents to prepare them "
    "for question answering and AI evaluation."
)

uploaded_file = st.file_uploader(
    "Upload a PDF or TXT document",
    type=["pdf", "txt"]
)


def extract_text(file):
    """Extract readable text from a PDF or TXT file."""
    if file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file.getvalue()))
        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    return file.getvalue().decode("utf-8", errors="replace")


def split_into_chunks(text, chunk_size=800, overlap=120):
    """Split text into overlapping character chunks."""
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


if uploaded_file is not None:
    try:
        extracted_text = extract_text(uploaded_file)
        chunks = split_into_chunks(extracted_text)

        st.divider()
        st.subheader("Document processing results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Characters extracted", f"{len(extracted_text):,}")
        col2.metric("Chunks created", len(chunks))
        col3.metric("Words extracted", f"{len(extracted_text.split()):,}")

        if not extracted_text.strip():
            st.warning(
                "No readable text was found. "
                "If this is a scanned PDF, OCR may be required."
            )

        elif chunks:
            st.success("Document extracted and split successfully!")

            with st.expander("Preview extracted text"):
                st.text(extracted_text[:3000])

            with st.expander("Preview document chunks"):
                for index, chunk in enumerate(chunks[:5], start=1):
                    st.markdown(f"**Chunk {index}**")
                    st.write(chunk)
                    st.divider()

            st.session_state["document_chunks"] = chunks
            st.session_state["document_name"] = uploaded_file.name

            st.info(
                "Next: convert these chunks into embeddings "
                "so the AI can retrieve relevant information."
            )

    except Exception as error:
        st.error(f"Could not process the document: {error}")
