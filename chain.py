from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from retriever import Retriever
from context import format_context

_CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}"),
    ("human",
     "Given the conversation above, rephrase the question as a self-contained question "
     "that includes all necessary context. Return only the rephrased question."),
])


def build_chain(retriever: Retriever) -> RunnableWithMessageHistory:
    model = ChatOpenAI()
    condense_chain = _CONDENSE_PROMPT | model | StrOutputParser()

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a YouTube video. "
         "Use only the provided context. If you can't answer from the context, say so."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    store: dict[str, ChatMessageHistory] = {}

    def get_session_history(session_id: str) -> ChatMessageHistory:
        if session_id not in store:
            store[session_id] = ChatMessageHistory()
        return store[session_id]

    def retrieve_and_format(input_dict: dict) -> dict:
        history = get_session_history(input_dict.get("session_id", "default"))
        standalone = (
            condense_chain.invoke({
                "question": input_dict["question"],
                "chat_history": history.messages,
            })
            if history.messages
            else input_dict["question"]
        )
        docs: list[Document] = retriever.retrieve(standalone)
        context = (
            "No relevant context found in the video."
            if not docs
            else format_context(docs)
        )
        return {**input_dict, "context": context}

    chain = RunnableLambda(retrieve_and_format) | prompt | model | StrOutputParser()

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )
