import os
import pandas as pd
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


class RAGEngine:
    def __init__(self):
        self.data_path = "data/diseases.csv"
        self.vector_path = "vectorstore"

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        index_file = os.path.join(self.vector_path, "index.faiss")
        if os.path.exists(index_file):
            self.vectorstore = FAISS.load_local(
                self.vector_path,
                self.embedding_model,
                # Safe here only because this is your own local index
                allow_dangerous_deserialization=True,
            )
        else:
            self.vectorstore = self.build_vectorstore()

    def build_vectorstore(self):
        df = pd.read_csv(self.data_path).dropna(subset=["disease_name", "symptoms", "description", "department"])

        documents = []
        for _, row in df.iterrows():
            text = (
                f"Disease Name: {row['disease_name']}\n"
                f"Symptoms: {row['symptoms']}\n"
                f"Description: {row['description']}\n"
                f"Department: {row['department']}"
            )
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "disease_name": str(row["disease_name"]),
                        "department": str(row["department"]),
                    },
                )
            )

        vectorstore = FAISS.from_documents(documents, self.embedding_model)
        vectorstore.save_local(self.vector_path)
        return vectorstore

    def retrieve(self, query, k=5):
        return self.vectorstore.similarity_search(query, k=k)

    def build_context(self, docs, max_chars=2500):
        chunks = []
        total = 0
        for doc in docs:
            text = doc.page_content.strip()
            if not text:
                continue
            if total + len(text) > max_chars:
                break
            chunks.append(text)
            total += len(text)
        return "\n\n".join(chunks)
