import streamlit as st
from app.ingestion import load_pdf
from app.chunking import split_documents
from app.embeddings import get_embedding_model
from app.vector_store import store_in_chroma
from app.retriever import load_vectorstore, retrieve_chunks
from app.rag_chain import generate_answer

st.title("📄 Document RAG Chatbot")

# -------------------------
# Initialize session state
# -------------------------
if "collection_name" not in st.session_state:
    st.session_state.collection_name = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

# -------------------------
# File Upload
# -------------------------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with st.spinner("Processing document..."):

        documents = load_pdf(uploaded_file)
        chunks = split_documents(documents)

        embedding_model = get_embedding_model()
        collection_name = store_in_chroma(chunks, embedding_model)

        st.session_state.embedding_model = embedding_model
        st.session_state.collection_name = collection_name

    st.success("Document processed successfully!")

# -------------------------
# Question Section
# -------------------------
if st.session_state.collection_name:

    st.divider()
    st.subheader("Ask a Question")

    query = st.text_input("Enter your question")

    if query:

        vectorstore = load_vectorstore(
            st.session_state.embedding_model,
            st.session_state.collection_name
        )

        # Retrieve relevant chunks
        semantic_results = retrieve_chunks(vectorstore, query, k=8)

        # Always include first chunk (resume header)
        header_chunk = vectorstore.similarity_search("", k=1)

        results = header_chunk + semantic_results

        # Generate final answer ONLY
        answer = generate_answer(query, results)

        st.markdown("### Answer")
        st.success(answer)