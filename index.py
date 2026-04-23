import os
from abc import ABC, abstractmethod

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from dotenv import load_dotenv

load_dotenv()


class BaseVectorIndex(ABC):
    @abstractmethod
    def build_index(self) -> VectorStore:
        ...


_CACHE_DIR = ".faiss_cache"


class FAISSIndex(BaseVectorIndex):
    def __init__(self, documents: list[Document], video_id: str):
        self._embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        self._documents = documents
        self._cache_path = os.path.join(_CACHE_DIR, video_id)

    def build_index(self) -> VectorStore:
        if os.path.exists(self._cache_path):
            print(f"Loading cached index for '{self._cache_path}'")
            return FAISS.load_local(
                self._cache_path,
                self._embedding_model,
                allow_dangerous_deserialization=True,
            )

        print("Building new index...")
        vector_store = FAISS.from_documents(
            documents=self._documents,
            embedding=self._embedding_model,
        )
        os.makedirs(self._cache_path, exist_ok=True)
        vector_store.save_local(self._cache_path)
        return vector_store
