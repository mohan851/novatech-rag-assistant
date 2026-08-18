import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    """Load all .txt files from the data/ folder."""
    loader = DirectoryLoader(
        DATA_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


def split_documents(documents):
    """Chunk documents for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_vectorstore():
    """Build a fresh Chroma index from the data/ folder and persist it."""
    documents = load_documents()
    chunks = split_documents(documents)
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    return vectorstore


def load_vectorstore():
    """Load an already-persisted Chroma index."""
    embeddings = get_embeddings()
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


def get_vectorstore():
    """Build the index if it doesn't exist yet, otherwise load it from disk."""
    if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
        return build_vectorstore()
    return load_vectorstore()


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    return ChatGroq(
        api_key=api_key,
        model="qwen/qwen3.6-27b",
        temperature=0.3,
        max_tokens=500,
    )


QA_PROMPT = ChatPromptTemplate.from_template(
    "You are a helpful internal assistant for NovaTech Solutions.\n"
    "Answer the question using ONLY the context provided below.\n"
    "If the answer is not contained in the context, say you don't have "
    "that information rather than guessing.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def get_qa_chain():
    """
    Build an LCEL RAG chain backed by the persisted Chroma index.

    LangChain 1.x removed the old langchain.chains.RetrievalQA class, so this
    uses the current pipe-based (LCEL) pattern instead.

    Invoke it with a plain string question:
        result = chain.invoke("How many leave days do I get?")
        result["answer"]   -> str
        result["context"]  -> list[Document] (the retrieved source chunks)
    """
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = get_llm()

    answer_chain = (
        {
            "context": lambda x: format_docs(x["context"]),
            "question": lambda x: x["question"],
        }
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )

    rag_chain = RunnableParallel(
        context=retriever,
        question=RunnablePassthrough(),
    ) | RunnablePassthrough.assign(answer=answer_chain)

    return rag_chain


if __name__ == "__main__":
    # Quick manual test: python rag_pipeline.py
    chain = get_qa_chain()
    test_question = "How many days of annual leave do employees get?"
    result = chain.invoke(test_question)
    print("Q:", test_question)
    print("A:", result["answer"])
    print("Sources:", [d.metadata.get("source") for d in result["context"]])
