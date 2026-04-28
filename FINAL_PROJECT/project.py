import os
from datetime import datetime
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader, CSVLoader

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
log_file = f"session_report_{time_now}.log"

def write_log(text):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(log_file, "a", encoding="utf-8") as file:
        file.write(f"[{current_time}] {text}\n")

blocked_words = [
    "hack",
    "illegal",
    "bypass",
    "exploit"
]

def safety_check(user_input):
    text = user_input.lower()

    for word in blocked_words:
        if word in text:
            return False

    return True

embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model
)

db = Chroma(
    persist_directory=chroma_path,
    embedding_function=embeddings
)

if len(db.get()["ids"]) == 0:
    print("Creating vector store...")

    all_docs = []

    pdf_loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    all_docs.extend(pdf_loader.load())

    txt_loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader
    )
    all_docs.extend(txt_loader.load())

    csv_loader = DirectoryLoader(
        path=docs_path,
        glob="**/*.csv",
        loader_cls=CSVLoader
    )
    all_docs.extend(csv_loader.load())

    print("Total loaded documents:", len(all_docs))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=70
    )

    chunks = splitter.split_documents(all_docs)

    print("Total chunks created:", len(chunks))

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

prompt = ChatPromptTemplate.from_template("""
Answer only using the provided context.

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

print("\nRAG Document Intelligence Terminal")
print("Type your question")
print("Type /sources to list indexed files")
print("Type exit to quit\n")


while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye")
        break

    if user_input.lower() == "/sources":
        print("\nIndexed Files:")

        for file in os.listdir(docs_path):
            print("-", file)

        print()
        continue

    if not safety_check(user_input):
        print("\nRequest blocked by safety check\n")
        continue

    result = rag_chain.invoke({
        "input": user_input
    })

    answer = result["answer"]

    print("\nAI Answer:")
    print(answer)

    write_log(f"\nQuestion: {user_input}")
    write_log(f"Answer: {answer}")

    print("\nRetrieved Sources:")

    docs_with_scores = db.similarity_search_with_score(
        user_input,
        k=3
    )

    for i, (doc, score) in enumerate(docs_with_scores, 1):
        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        preview = doc.page_content[:200]

        print(f"\nRank {i}")
        print("File:", source)
        print("Score:", round(score, 4))
        print("Preview:", preview)

        write_log(f"Source: {source}")
        write_log(f"Score: {round(score, 4)}")
        write_log(f"Preview: {preview}")