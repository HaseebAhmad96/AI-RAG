import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma

load_dotenv()

docs_path = os.getenv("docs_path")
faiss_path = os.getenv("faiss_path")
chroma_path = os.getenv("chroma_path")
embedding_model = os.getenv("embedding_model")

def load_pdf_files(folder_path):
    loader = DirectoryLoader(
        path=folder_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
    )
    documents = loader.load()
    return documents

st.set_page_config(page_title="Vector Store Search", layout="wide")
st.title("🔍 Vector Store Search - FAISS & Chroma")
st.markdown("Load PDF documents, embed them, store in **FAISS** and **Chroma**, then search with a query.")

st.divider()

st.subheader("🔧 Configuration (from .env)")
c1, c2, c3, c4 = st.columns(4)
c1.text_input("Docs Path", value=docs_path or "Not set", disabled=True)
c2.text_input("FAISS Path", value=faiss_path or "Not set", disabled=True)
c3.text_input("Chroma Path", value=chroma_path or "Not set", disabled=True)
c4.text_input("Embedding Model", value=embedding_model or "Not set", disabled=True)

st.divider()

if "faiss_db" not in st.session_state: st.session_state.faiss_db = None
if "chroma_db" not in st.session_state: st.session_state.chroma_db = None
if "embeddings" not in st.session_state: st.session_state.embeddings = None
if "chunks_count" not in st.session_state: st.session_state.chunks_count = 0

st.subheader("📂 Step 1: Load Documents & Build Vector Stores")

if st.button("🚀 Load PDFs & Initialize Vector Stores", key="load_btn"):
    with st.spinner("Loading PDFs..."):
        try:
            pdf_docs = load_pdf_files(docs_path)
            st.success(f"✅ Loaded **{len(pdf_docs)}** PDF document(s)")

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=300,
                chunk_overlap=30
            )
            chunks = splitter.split_documents(pdf_docs)
            st.session_state.chunks_count = len(chunks)

            print("Total chunks created:", len(chunks))
            st.info(f"🧩 Total chunks created: **{len(chunks)}**")

        except Exception as e:
            st.error(f"❌ Error loading PDFs: {e}")
            st.stop()

    with st.spinner("Loading embedding model..."):
        try:
            embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
            st.session_state.embeddings = embeddings
            st.success(f"✅ Embedding model loaded: `{embedding_model}`")
        except Exception as e:
            st.error(f"❌ Error loading embeddings: {e}")
            st.stop()

    with st.spinner("Initializing FAISS store..."):
        try:
            if os.path.exists(faiss_path):
                print("Loading existing FAISS store...")
                st.info("📦 Loading existing FAISS store...")
                faiss_db = FAISS.load_local(
                    faiss_path,
                    embeddings,
                    allow_dangerous_deserialization=True
                )
            else:
                print("Creating new FAISS store...")
                st.info("🆕 Creating new FAISS store...")
                faiss_db = FAISS.from_documents(chunks, embeddings)
                faiss_db.save_local(faiss_path)

            st.session_state.faiss_db = faiss_db
            st.success("✅ FAISS store ready")
        except Exception as e:
            st.error(f"❌ FAISS error: {e}")
            st.stop()

    with st.spinner("Initializing Chroma store..."):
        try:
            print("Loading or creating Chroma store...")
            st.info("📦 Loading or creating Chroma store...")
            chroma_db = Chroma(
                persist_directory=chroma_path,
                embedding_function=embeddings
            )
            if len(chroma_db.get()["ids"]) == 0:
                chroma_db.add_documents(chunks)
                print("Documents added to Chroma")
                st.info("📥 Documents added to Chroma")

            st.session_state.chroma_db = chroma_db
            st.success("✅ Chroma store ready")
        except Exception as e:
            st.error(f"❌ Chroma error: {e}")
            st.stop()

    st.success("🎉 All vector stores initialized! You can now run a search below.")

st.divider()

st.subheader("🔎 Step 2: Search Vector Stores")

query = st.text_input("Enter your search query:", placeholder="e.g. What is machine learning?")

if st.button("🔍 Search", key="search_btn"):
    if st.session_state.faiss_db is None or st.session_state.chroma_db is None:
        st.warning("⚠️ Please load and initialize vector stores first (Step 1).")
    elif not query.strip():
        st.warning("⚠️ Please enter a search query.")
    else:
        faiss_db  = st.session_state.faiss_db
        chroma_db = st.session_state.chroma_db

        tab_faiss, tab_chroma = st.tabs(["⚡ FAISS Results", "🟣 Chroma Results"])

        with tab_faiss:
            try:
                print("\n\t\t\tFAISS Results\n")
                faiss_results = faiss_db.similarity_search_with_score(query, k=3)

                if not faiss_results:
                    st.info("No results found.")
                else:
                    for i, (doc, score) in enumerate(faiss_results, 1):
                        source  = os.path.basename(doc.metadata.get("source", "Unknown"))
                        content = doc.page_content[:500]

                        print(f"Result {i}")
                        print("Source:", source)
                        print("Score:", round(score, 4))
                        print("Content:")
                        print(content)

                        with st.expander(f"Result {i} — 📄 {source}  |  Score: {round(score, 4)}"):
                            col1, col2 = st.columns([1, 3])
                            col1.metric("Score", round(score, 4))
                            col2.markdown(f"**Source:** `{source}`")
                            st.markdown("**Content Preview:**")
                            st.text(content)

            except Exception as e:
                st.error(f"❌ FAISS search error: {e}")

        with tab_chroma:
            try:
                print("\n\t\t\tChroma Results\n")
                chroma_results = chroma_db.similarity_search_with_score(query, k=3)

                if not chroma_results:
                    st.info("No results found.")
                else:
                    for i, (doc, score) in enumerate(chroma_results, 1):
                        source  = os.path.basename(doc.metadata.get("source", "Unknown"))
                        content = doc.page_content[:500]

                        print(f"Result {i}")
                        print("Source:", source)
                        print("Score:", round(score, 4))
                        print("Content:")
                        print(content)

                        with st.expander(f"Result {i} - 📄 {source}  -  Score: {round(score, 4)}"):
                            col1, col2 = st.columns([1, 3])
                            col1.metric("Score", round(score, 4))
                            col2.markdown(f"**Source:** `{source}`")
                            st.markdown("**Content Preview:**")
                            st.text(content)

            except Exception as e:
                st.error(f"❌ Chroma search error: {e}")

if __name__ == "__main__":
    pass