from langchain_community.document_loaders import PyPDFLoader
import tempfile


def load_pdf(uploaded_file):
    """
    Takes Streamlit uploaded file
    Saves temporarily
    Returns LangChain Document objects
    """

    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    return documents