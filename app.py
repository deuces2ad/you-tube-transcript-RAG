import re
import streamlit as st

from main import build_pipeline
from chain import build_chain


def _extract_video_id(raw: str) -> str:
    # handles full URLs (youtube.com/watch?v=, youtu.be/) and bare IDs
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", raw)
    return match.group(1) if match else raw.strip()


st.set_page_config(page_title="YouTube RAG Chat", layout="centered")
st.title("YouTube RAG Chat")

# --- Sidebar: video loader ---
with st.sidebar:
    st.header("Load a Video")
    video_input = st.text_input("YouTube URL or Video ID", placeholder="https://youtube.com/watch?v=...")
    load_btn = st.button("Load", use_container_width=True)

    if load_btn and video_input:
        video_id = _extract_video_id(video_input)
        if video_id != st.session_state.get("video_id"):
            with st.spinner("Fetching transcript and building index…"):
                try:
                    retriever = build_pipeline(video_id)
                    st.session_state.chain = build_chain(retriever)
                    st.session_state.video_id = video_id
                    st.session_state.messages = []
                    st.success(f"Loaded `{video_id}`")
                except Exception as e:
                    st.error(f"Failed to load video: {e}")
        else:
            st.info("Video already loaded.")

    if "video_id" in st.session_state:
        st.caption(f"Active video: `{st.session_state.video_id}`")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# --- Chat area ---
if "chain" not in st.session_state:
    st.info("Load a YouTube video from the sidebar to start chatting.")
    st.stop()

for msg in st.session_state.get("messages", []):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if query := st.chat_input("Ask anything about the video…"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    video_id = st.session_state.video_id
    config = {"configurable": {"session_id": f"video_{video_id}"}}

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            answer = st.session_state.chain.invoke(
                {"question": query, "session_id": f"video_{video_id}"},
                config=config,
            )
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
