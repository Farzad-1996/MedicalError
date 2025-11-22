import os
import pandas as pd
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    # Load your OpenAI API key
    api_key = os.getenv('OPENAI_API_KEY')

    # Initialize embedding model
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    # Load your training data
    df = pd.read_csv('')

    # Fill NaNs and convert "Error Sentence ID" to str
    df["Error Sentence ID"] = df["Error Sentence ID"].fillna("CORRECT").astype(str)
    df["Corrected Sentence"] = df["Corrected Sentence"].fillna("NA")

    # Combine fields into a single content string
    docs = []
    for idx, row in df.iterrows():
        content = (
            f"Text: {row['Sentences']}\n"
            f"Error: {row['Error Sentence ID']}\n"
            f"Correction: {row['Corrected Sentence']}"
        )
        doc = Document(page_content=content, metadata={"row": idx})
        docs.append(doc)

    # Split if necessary
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    all_splits = text_splitter.split_documents(docs)

    # Create Chroma vector store
    vector_store = Chroma(
        collection_name="MEDIQA_ERROR_CORRECTION",
        embedding_function=embeddings,
        persist_directory="/projects/ouzuner/fahmed34/Error/chroma_langchain_db",
    )

    # Add documents to the vector store
    vector_store.add_documents(all_splits)

    print("Vector store created and saved successfully.")



