from langchain_community.retrievers import BM25Retriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


class Retriever:
    def __init__(
        self,
        vector_store: VectorStore,
        chunks: list[Document],
        k: int = 10,
        top_n: int = 4,
        score_threshold: float = 0.2,
    ):
        semantic = vector_store.as_retriever(search_kwargs={"k": k})
        bm25 = BM25Retriever.from_documents(chunks, k=k)

        # semantic gets higher weight — it's stronger for conceptual queries
        # BM25 covers exact tokens: names, numbers, jargon
        ensemble = EnsembleRetriever(
            retrievers=[semantic, bm25],
            weights=[0.6, 0.4],
        )

        compressor = FlashrankRerank(top_n=top_n)
        self._retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=ensemble,
        )
        self._score_threshold = score_threshold

    def retrieve(self, query: str) -> list[Document]:
        docs = self._retriever.invoke(query)
        return [
            doc for doc in docs
            if doc.metadata.get("relevance_score", 1.0) >= self._score_threshold
        ]
