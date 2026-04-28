import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

docs_path = os.getenv("docs_path")
chroma_path = os.getenv("chroma_path")
embedding_model = os.getenv("embedding_model")

groq_api_key = os.getenv("groq_api_key")
groq_model = os.getenv("groq_model")

time_now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_file = f"chat_log_{time_now}.log"


def write_log(text):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(f"[{current_time}] {text}\n")

embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model
)

db = Chroma(
    persist_directory=chroma_path,
    embedding_function=embeddings
)

if len(db.get()["ids"]) == 0:
    print("Creating vector store...")

    loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=60
    )

    chunks = splitter.split_documents(documents)

    db.add_documents(chunks)

    print("Documents indexed successfully")

else:
    print("Existing Chroma store loaded")

retriever = db.as_retriever(
    search_kwargs={"k": 3}
)

llm = ChatGroq(
    api_key=groq_api_key,
    model=groq_model
)

prompt = ChatPromptTemplate.from_template
("""
Answer the question only using the provided context.

Context:
{context}

Question:
{input}
""")

document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    document_chain
)

print("\nType your question")
print("Type /sources to list indexed PDFs")
print("Type exit to quit\n")


while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye")
        break

    if user_input.lower() == "/sources":
        files = os.listdir(docs_path)

        print("\nIndexed Documents:")
        for file in files:
            if file.endswith(".pdf"):
                print("-", file)

        print()
        continue

    result = rag_chain.invoke({
        "input": user_input
    })

    answer = result["answer"]

    print("\nAI Answer:")
    print(answer)

    write_log(f"Question: {user_input}")
    write_log(f"Answer: {answer}")

    print("\nSources Used:")

    for doc in result["context"]:
        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        preview = doc.page_content[:150]

        print(f"\nFile: {source}")
        print("Preview:", preview)

        write_log(f"Source: {source}")
        write_log(f"Preview: {preview}")