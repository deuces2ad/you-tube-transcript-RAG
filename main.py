from transcript import YouTubeTranscriptFetcher
from chunking import TranscriptChunker
from index import FAISSIndex
from retriever import Retriever
from chain import build_chain


def build_pipeline(video_id: str) -> Retriever:
    transcript_text = YouTubeTranscriptFetcher(video_id).fetch_text()
    chunks = TranscriptChunker(chunk_size=1000, chunk_overlap=200).chunk(transcript_text, video_id=video_id)
    vector_store = FAISSIndex(documents=chunks, video_id=video_id).build_index()
    return Retriever(vector_store=vector_store, chunks=chunks)


def run_repl(video_id: str) -> None:
    retriever = build_pipeline(video_id)
    chain = build_chain(retriever)
    config = {"configurable": {"session_id": f"video_{video_id}"}}

    print("Ask anything about the video. Press Ctrl+C or enter blank to quit.\n")
    while True:
        query = input("You: ").strip()
        if not query:
            break
        answer = chain.invoke({"question": query, "session_id": f"video_{video_id}"}, config=config)
        print(f"\nAssistant: {answer}\n")


if __name__ == "__main__":
    run_repl("Gfr50f6ZBvo")
