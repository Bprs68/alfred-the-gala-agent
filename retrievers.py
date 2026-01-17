import os
import logging
import sys
from typing import List, Optional, Callable

import datasets
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import tool

# --- Configuration & Logging ---
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# --- Core Classes ---

# --- Shared Embedding Model (Singleton) ---
_shared_embeddings = None

def get_shared_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Returns a single instance of the embedding model shared across all managers."""
    global _shared_embeddings
    if _shared_embeddings is None:
        logger.info(f"Loading shared embedding model: {model_name}")
        _shared_embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    return _shared_embeddings

class VectorStoreManager:
    """Manages the lifecycle of a FAISS vector store and its retriever."""
    
    def __init__(self, index_name: str, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.index_path = f"{index_name}_index"
        self.embedding_model_name = embedding_model_name
        self._vectorstore = None
        self._retriever = None

    @property
    def embeddings(self):
        """Access the shared embedding model."""
        return get_shared_embeddings(self.embedding_model_name)

    def load_or_create(self, document_factory: Callable[[], List[Document]]):
        """
        Loads index from disk if exists. 
        Only calls document_factory and creates a new index if none exists.
        """
        try:
            if os.path.exists(self.index_path):
                logger.info(f"Loading existing index from: {self.index_path}")
                self._vectorstore = FAISS.load_local(
                    self.index_path, 
                    self.embeddings, 
                    allow_dangerous_deserialization=True
                )
            else:
                logger.info(f"Local index '{self.index_path}' not found. Fetching documents...")
                documents = document_factory()
                if not documents:
                    raise ValueError(f"No documents returned by factory for index '{self.index_path}'")
                
                logger.info(f"Creating new FAISS index: {self.index_path}")
                self._vectorstore = FAISS.from_documents(documents, self.embeddings)
                self._vectorstore.save_local(self.index_path)
                logger.info(f"Index saved successfully.")

            self._retriever = self._vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            )
            return self._retriever
        except Exception as e:
            logger.error(f"Failed to initialize retriever '{self.index_path}': {e}")
            return None

    def invoke(self, query: str) -> str:
        """Helper to invoke the retriever and format results."""
        if not self._retriever:
            return "Error: Retriever not initialized. Check logs for details."
        
        try:
            docs = self._retriever.invoke(query)
            if not docs:
                return f"No matches found for: '{query}'"
            
            output = [f"\n--- Results for '{query}' ---"]
            for i, doc in enumerate(docs):
                output.append(f"\n[Result {i+1}]\n{doc.page_content}")
            return "\n".join(output)
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return f"Error during retrieval: {str(e)}"

# --- Data Loading Logic ---

def load_gala_guest_docs() -> List[Document]:
    """Loads and transforms the gala guest dataset. Only called when creating index."""
    try:
        logger.info("Downloading/Loading dataset from Hugging Face...")
        dataset = datasets.load_dataset("agents-course/unit3-invitees", split="train")
        return [
            Document(
                page_content=(
                    f"Name: {g['name']}\n"
                    f"Relation: {g['relation']}\n"
                    f"Description: {g['description']}\n"
                    f"Email: {g['email']}"
                ),
                metadata={"name": g['name']}
            )
            for g in dataset
        ]
    except Exception as e:
        logger.error(f"Dataset loading failed: {e}")
        return []

# --- Initialization of Managers ---

# 1. Guest Info Manager
# We pass the function itself (load_gala_guest_docs) without calling it!
# This ensures it only runs if the index doesn't exist.
guest_manager = VectorStoreManager("guest_details")
guest_retriever = guest_manager.load_or_create(load_gala_guest_docs)

# Example: Adding a second retriever (e.g., for event schedule)
# def load_schedule_docs(): 
#     return [Document(page_content="8 PM: Opening Toast", metadata={"time": "20:00"})]
# schedule_manager = VectorStoreManager("event_schedule")
# schedule_retriever = schedule_manager.load_or_create(load_schedule_docs)

if __name__ == "__main__":
    # Test
    print(guest_manager.invoke("Lady Ada Lovelace"))
