import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, CSVLoader, WebBaseLoader

load_dotenv()

Doc_Folder = os.getenv("doc_path")
Web_URL = os.getenv("web_url")

def print_documents(documents, source_label):
    print(f"Source:{source_label} , {len(documents)} documents loaded")
    
    for index, doc in enumerate(documents):
        print(f"Document #{index + 1}")
        preview = doc.page_content[:200].strip()
        print(f"Content Preview: {preview}\n")
        print(f"Metadata: {doc.metadata}")

def load_txt_files(folder_path):
    loader = DirectoryLoader(path=folder_path, glob="**/*.txt", loader_cls=TextLoader)
    return loader.load()

def load_pdf_files(folder_path):
    loader = DirectoryLoader(path=folder_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    return loader.load()

def load_csv_files(folder_path):
    loader = DirectoryLoader(path=folder_path, glob="**/*.csv", loader_cls=CSVLoader)
    return loader.load()

def load_web_page(url):
    loader = WebBaseLoader(url)
    return loader.load()

def main():
    print(f"Folder: {Doc_Folder}")
    print(f"Web URL: {Web_URL}")
    
    txt_docs = load_txt_files(Doc_Folder)
    pdf_docs = load_pdf_files(Doc_Folder)
    csv_docs = load_csv_files(Doc_Folder)
    web_docs = load_web_page(Web_URL)
    
    print_documents(txt_docs, "txt Files")
    print_documents(pdf_docs, "pdf Files")
    print_documents(csv_docs, "csv Files")
    print_documents(web_docs, "Web URL")
    
    print("Total Documents Loaded Per Source:")
    print(f"txt Files: {len(txt_docs)} documents")
    print(f"pdf Files: {len(pdf_docs)} documents")
    print(f"csv Files: {len(csv_docs)} documents")
    print(f"Web URL: {len(web_docs)} documents")
    
    total = len(txt_docs) + len(pdf_docs) + len(csv_docs) + len(web_docs)
    print(f"Total: {total} documents")
    
    return txt_docs, pdf_docs, csv_docs, web_docs

def display_documents_in_ui(documents, source_label):
    st.markdown(f"**Source: {source_label} — {len(documents)} documents loaded**")
    
    for index, doc in enumerate(documents):
        st.text(f"Document #{index + 1}")
        preview = doc.page_content[:200].strip()
        
        st.text(f"Content Preview: {preview}")
        st.text(f"Metadata: {doc.metadata}")
        st.markdown("---")

st.set_page_config(page_title="Multi-Source Document Ingestion", layout="wide")
st.title("📄 Multi-Source Document Ingestion")

st.subheader("🔧 Configuration (from .env)")
col1, col2 = st.columns(2)
col1.text_input("Document Folder", value=Doc_Folder or "Not set", disabled=True)
col2.text_input("Web URL", value=Web_URL or "Not set", disabled=True)

st.divider()

if st.button("🚀 Load All Documents"):
    with st.spinner("Loading documents from all sources..."):
        try:
            txt_docs, pdf_docs, csv_docs, web_docs = main()

            st.subheader("🖨️ Document Print Output (mirrors terminal)")
            display_documents_in_ui(txt_docs, "txt Files")
            display_documents_in_ui(pdf_docs, "pdf Files")
            display_documents_in_ui(csv_docs, "csv Files")
            display_documents_in_ui(web_docs, "Web URL")

            st.divider()

            st.subheader("📊 Summary")
            total = len(txt_docs) + len(pdf_docs) + len(csv_docs) + len(web_docs)
            s_col1, s_col2, s_col3, s_col4, s_col5 = st.columns(5)
            
            s_col1.metric("TXT Files", len(txt_docs))
            s_col2.metric("PDF Files", len(pdf_docs))
            s_col3.metric("CSV Files", len(csv_docs))
            s_col4.metric("Web Pages", len(web_docs))
            s_col5.metric("Total", total)

            st.divider()

            st.subheader("🗂️ Document Explorer")
            tab1, tab2, tab3, tab4 = st.tabs(["📝 TXT", "📕 PDF", "📊 CSV", "🌐 Web"])

            def display_docs(tab, docs, label):
                with tab:
                    st.markdown(f"**{len(docs)} document(s) loaded from {label}**")
                    for i, doc in enumerate(docs):
                        with st.expander(f"Document #{i+1}"):
                            st.markdown("**Content Preview:**")
                            st.text(doc.page_content[:200].strip())
                            st.markdown("**Metadata:**")
                            st.json(doc.metadata)

            display_docs(tab1, txt_docs, "TXT Files")
            display_docs(tab2, pdf_docs, "PDF Files")
            display_docs(tab3, csv_docs, "CSV Files")
            display_docs(tab4, web_docs, "Web URL")

        except Exception as e:
            st.error(f"❌ Error: {e}")


if __name__ == "__main__":
    pass