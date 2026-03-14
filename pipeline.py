import os
from dotenv import load_dotenv

# Embeddings & Vector Store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# LLM
from langchain_groq import ChatGroq

# Prompts & Chains
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Loaders & Splitters
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --- CONFIGURATION ---
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"


def run_ingestion():
    print(f"Checking for PDFs in {DATA_PATH}...")

    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"Created {DATA_PATH} folder. Please add PDFs and restart.")
        return None

    loader = DirectoryLoader(DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()

    if not documents:
        print("No PDF files found.")
        return None

    # Better chunking for large medical PDFs
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    db = FAISS.from_documents(chunks, embeddings)

    db.save_local(DB_FAISS_PATH)

    print(f"Vector DB saved at {DB_FAISS_PATH}")

    return db


def setup_rag_system():

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if not os.path.exists(DB_FAISS_PATH):

        db = run_ingestion()

        if db is None:
            return None

    else:

        db = FAISS.load_local(
            DB_FAISS_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )

    llm = ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0.5,
        max_tokens=512,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = PromptTemplate(
        input_variables=["context", "input"],
        template="""
You are a medical assistant answering questions using medical documents.

Use ONLY the provided context to answer the question.
If relevant information exists in the context, explain it clearly.
Do not say the information is missing if it is present.

Context:
{context}

Question:
{input}

Answer:
"""
    )

    combine_chain = create_stuff_documents_chain(llm, prompt)

    retriever = db.as_retriever(search_kwargs={"k": 5})

    return create_retrieval_chain(retriever, combine_chain)


def main():

    print("--- Initializing RAG Pipeline ---")

    rag_chain = setup_rag_system()

    if not rag_chain:
        return

    print("PDF Chat Ready! (type 'exit' to quit)\n")

    while True:

        query = input("> ")

        if query.lower() in {"exit", "quit"}:
            break

        if not query.strip():
            continue

        response = rag_chain.invoke({"input": query})

        print(f"\nAI: {response['answer']}")

        print("\nSOURCE DOCUMENTS:")

        for doc in response["context"]:

            preview = doc.page_content[:100].replace("\n", " ")

            print(f"- {doc.metadata} -> {preview}...")

        print("\n" + "-" * 30)


if __name__ == "__main__":
    main()