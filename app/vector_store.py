from langchain_community.vectorstores import Chroma
import uuid

def store_in_chroma(chunks, embedding_model):
    collection_name = str(uuid.uuid4())

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db",
        collection_name=collection_name
    )

    vectorstore.persist()
    return collection_name