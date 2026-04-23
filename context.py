from langchain_core.documents import Document


def format_context(docs: list[Document]) -> str:
    parts = [
        f"[video: {doc.metadata.get('video_id', '?')} | chunk: {doc.metadata.get('chunk_index', '?')}]\n{doc.page_content}"
        for doc in docs
    ]
    return "\n\n".join(parts)
