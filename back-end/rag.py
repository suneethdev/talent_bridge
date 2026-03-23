"""
TalentBridge AI — RAG Pipeline (LangChain 0.3 compatible)

Uses:
  - PGEngine + PGVectorStore  (langchain-postgres >= 0.0.14, replaces PGVector)
  - create_history_aware_retriever  (replaces ConversationalRetrievalChain)
  - create_retrieval_chain + create_stuff_documents_chain  (replaces RetrievalQA)
  - RunnableWithMessageHistory + InMemoryChatMessageHistory  (replaces ConversationBufferWindowMemory)
  - ChatGroq  (langchain-groq)
  - HuggingFaceEmbeddings  (langchain-huggingface)
"""
import os
from decouple import config
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from database import get_connection_string_lang_chain
from talent_bridge_data import KNOWLEDGE_BASE

_rag_chain = None
_session_histories: dict = {}
TABLE_NAME = "talentbridge_kb"
EMBEDDING_SIZE  = 384

REPHRASE_SYSTEM = """Given the chat history and the latest user question,
reformulate the question as a standalone question that can be understood
without the chat history. Do NOT answer it — just rephrase it if needed,
otherwise return it as-is."""

REPHRASE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", REPHRASE_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

ANSWER_SYSTEM = """You are TalentBridge AI, a friendly and professional recruitment assistant.
Your job is to help candidates learn about job opportunities, the application process,
required skills, and how our AI-powered platform works.

Use the retrieved context below to answer the question.
If the context does not contain the answer, say you don't have that specific information
and suggest the candidate contact support@talentbridge.ai.

Always be friendly, clear, concise, and professional.
When listing skills or steps, be specific and structured.

Context:
{context}"""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", ANSWER_SYSTEM),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

def _get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """
    Returns (or creates) an in-memory chat history for the given session_id.
    Each browser session / user gets their own isolated history.
    """
    if session_id not in _session_histories:
        _session_histories[session_id] = InMemoryChatMessageHistory()
    return _session_histories[session_id]

def init_rag() -> None:
    """
    Full RAG pipeline initialization using LangChain 0.3 APIs:

    1.  Enable pgvector extension in PostgreSQL
    2.  Load and chunk the knowledge base documents
    3.  Create embeddings with HuggingFace all-MiniLM-L6-v2
    4.  Store embeddings in PostgreSQL via PGVectorStore (langchain-postgres)
    5.  Build history-aware retriever (create_history_aware_retriever)
    6.  Build answer chain (create_stuff_documents_chain)
    7.  Combine into RAG chain (create_retrieval_chain)
    8.  Wrap with RunnableWithMessageHistory for per-session memory
    """
    global _rag_chain

    # ── Validate env ──────────────────────────────────────────────────────────
    groq_api_key = config("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("❌ GROQ_API_KEY not found in .env file!")

    # ── Step 2: Load and chunk documents ──────────────────────────────────────
    docs = [Document(page_content=text.strip()) for text in KNOWLEDGE_BASE]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f" {len(chunks)} chunks created from {len(docs)} documents")

    # ── Step 3: Load embedding model ──────────────────────────────────────────
    print(" Loading embedding model (all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── Step 4: Store embeddings in PostgreSQL via PGVectorStore ──────────────
    # PGEngine manages the SQLAlchemy engine for langchain-postgres
    print("Setting up PGVectorStore in PostgreSQL...")
    connection_string = get_connection_string_lang_chain()
    engine = PGEngine.from_connection_string(url=connection_string)

    # Create the table (safe to call on every startup — skips if exists)
    # engine.init_vectorstore_table(
    #     table_name=TABLE_NAME,
    #     vector_size=EMBEDDING_SIZE,
    #     overwrite_existing=False,
    # )

    # Create the vector store instance
    vectorstore = PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
    )

    # Add documents (only inserts if table is empty — avoids duplicates)
    existing = vectorstore.similarity_search("test", k=1)
    if not existing:
        print("Inserting knowledge base into PostgreSQL...")
        vectorstore.add_documents(chunks)
        print(f"{len(chunks)} chunks stored in PostgreSQL ({TABLE_NAME})")
    else:
        print("Knowledge base already in PostgreSQL — skipping insert")

    # ── Step 5: Set up Groq LLM ───────────────────────────────────────────────
    llm = ChatGroq(
        api_key=groq_api_key,
        model="llama-3.3-70b-versatile",
        temperature=0.5,
        max_tokens=1024,
    )
    print("Groq LLM (llama-3.3-70b-versatile) connected")

    # ── Step 6: Build history-aware retriever ─────────────────────────────────
    # This rephrases follow-up questions using chat history before retrieval
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=retriever,
        prompt=REPHRASE_PROMPT,
    )

    # ── Step 7: Build the answer chain ────────────────────────────────────────
    answer_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=ANSWER_PROMPT,
    )

    # ── Step 8: Combine into full RAG chain ───────────────────────────────────
    rag_chain = create_retrieval_chain(
        retriever=history_aware_retriever,
        combine_docs_chain=answer_chain,
    )

    # ── Step 9: Wrap with per-session message history ─────────────────────────
    _rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history=_get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )
    print("RunnableWithMessageHistory ready (per-session memory)")





def rag_chat(user_message: str, session_id: str = "default") -> str:
    """
    Sends a user message through the RAG chain and returns the bot's answer.

    Args:
        user_message: The text sent by the user.
        session_id:   Unique ID per user/browser session for isolated history.
                      Frontend should pass a consistent ID (e.g. a UUID).

    Returns:
        The AI-generated answer string.
    """
    if _rag_chain is None:
        raise RuntimeError("RAG pipeline is not initialized. Call init_rag() first.")

    result = _rag_chain.invoke(
        {"input": user_message},
        config={"configurable": {"session_id": session_id}},
    )
    return result["answer"]
