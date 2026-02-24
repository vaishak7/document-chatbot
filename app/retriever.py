from langchain_community.vectorstores import Chroma


def load_vectorstore(embedding_model, collection_name):
    """
    Load a specific Chroma collection
    """
    return Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model,
        collection_name=collection_name
    )


def retrieve_chunks(vectorstore, query, k=3):
    """
    Retrieve top-k similar chunks
    """
    return vectorstore.similarity_search(query, k=k)