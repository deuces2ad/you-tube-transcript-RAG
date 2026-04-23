from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class TranscriptChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk(self, text: str, video_id: str) -> list[Document]:
        docs = self._splitter.create_documents(
            [text],
            metadatas=[{"video_id": video_id}],
        )
        for i, doc in enumerate(docs):
            doc.metadata["chunk_index"] = i
        return docs
