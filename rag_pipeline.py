import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_groq import ChatGroq


# 🔹 Load PDF
def load_pdf(file_path):
    loader = PyMuPDFLoader(file_path)
    return loader.load()


# 🔹 Split into chunks
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_documents(documents)


# 🔹 Embeddings (Multilingual)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


# 🔹 Store in ChromaDB
def create_vector_store(chunks, persist_dir="./chroma_db"):
    embeddings = get_embeddings()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    vectordb.persist()
    return vectordb


# 🔹 Load existing DB
def load_vector_store(persist_dir="./chroma_db"):
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )


# 🔹 LLM (Groq)
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    return ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.3
    )


# 🔹 Create RAG chain
def create_rag_chain(vectordb):
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    llm = get_llm()

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )


# 🔹 Ask question (UPDATED)
def ask_question(chain, query):
    response = chain.invoke({"query": query})
    return response["result"]


# 🔹 Multilingual summary (UPDATED)
def generate_summary(llm, documents):
    text = " ".join([doc.page_content for doc in documents[:20]])

    prompt = f"""
You are a multilingual AI assistant.

Summarize the following document in:
1. English
2. Hindi
3. Marathi

Keep the summary clear, accurate, and concise.

Document:
{text}
"""

    response = llm.invoke(prompt)
    return response.content
  
  
  
  
  # sample 
if __name__ == "__main__":
    print("Loading PDF...")
    docs = load_pdf("ml_ebook.pdf")

    print("Splitting...")
    chunks = split_documents(docs)

    print("Creating vector DB...")
    vectordb = create_vector_store(chunks)

    print("Creating RAG chain...")
    chain = create_rag_chain(vectordb)

    print("Generating summary...")
    llm = get_llm()
    summary = generate_summary(llm, docs)
    print("\nSUMMARY:\n", summary)

    print("\nAsking question...")
    answer = ask_question(chain, "What is this document about?")
    print("\nANSWER:\n", answer)  