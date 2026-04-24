# YouTube RAG Chat

Chat with any YouTube video using Retrieval-Augmented Generation (RAG). Paste a video URL, and ask questions about its content in a conversational interface.

## How it works

1. Fetches the video transcript via `youtube-transcript-api`
2. Splits the transcript into overlapping chunks
3. Builds a FAISS vector index + BM25 index over the chunks
4. On each question, retrieves the most relevant chunks (hybrid search + re-ranking with FlashRank)
5. Passes the context and conversation history to OpenAI GPT to generate an answer

## DEMO
<img width="960" height="522" alt="demo_gif" src="https://github.com/user-attachments/assets/1dfb5708-7404-4ed3-a404-40a027ac590b" />

## Features

- Conversational memory — follow-up questions are understood in context
- Hybrid retrieval (dense + sparse) with cross-encoder re-ranking
- Streamlit web UI and a CLI REPL
- Supports full YouTube URLs or bare video IDs

## Setup

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Install

```bash
pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

## Usage

### Streamlit app

```bash
streamlit run app.py
```

Open the sidebar, paste a YouTube URL or video ID, click **Load**, then start chatting.

### CLI REPL

Edit the video ID at the bottom of `main.py`, then run:

```bash
python main.py
```

## Project structure

```
├── app.py          # Streamlit web interface
├── main.py         # CLI REPL entry point
├── chain.py        # LangChain RAG chain with conversation history
├── retriever.py    # Hybrid retrieval + re-ranking
├── index.py        # FAISS index builder
├── chunking.py     # Transcript chunker
├── transcript.py   # YouTube transcript fetcher
├── context.py      # Context formatter for the prompt
└── requirements.txt
```

## Requirements

See [requirements.txt](requirements.txt).
