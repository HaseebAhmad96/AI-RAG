from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter, TokenTextSplitter

import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

pdf_path = os.getenv("pdf_path")
md_path = os.getenv("md_path")

def analyze_chunks(name, splitter, documents, chunk_overlap):

    print("\n\t\t\tAnalyzing:", name)
    chunks = splitter.split_documents(documents)

    lengths = []
    for chunk in chunks:
        lengths.append(len(chunk.page_content))

    total_chunks = len(chunks)
    min_length = min(lengths)
    max_length = max(lengths)
    avg_length = sum(lengths) / len(lengths)

    print("Total Chunks:", total_chunks)
    print("Min Length:", min_length)
    print("Max Length:", max_length)
    print("Average Length:", round(avg_length, 2))

    print("\n\t\t\tFirst 3 Chunks:\n")

    for i in range(min(3, total_chunks)):
        print(f"\tChunk {i+1}:")
        text = chunks[i].page_content
        if len(text) > chunk_overlap:
            main_part = text[:-chunk_overlap]
            overlap_part = text[-chunk_overlap:]
            print(main_part)
            print("\nOverlap Part")
            print(overlap_part)
        else:
            print(text)

    return {
        "name": name,
        "chunks": chunks,
        "total_chunks": total_chunks,
        "min_length": min_length,
        "max_length": max_length,
        "avg_length": round(avg_length, 2)
    }

st.set_page_config(page_title="Text Splitter Analyzer", layout="wide")

st.title("✂️ Text Splitter & Chunk Analyzer")
st.markdown("Analyze and compare chunking strategies across **CharacterTextSplitter**, **RecursiveCharacterTextSplitter**, and **TokenTextSplitter**.")

st.divider()

st.subheader("🔧 Configuration (from .env)")
col1, col2 = st.columns(2)
col1.text_input("PDF Path", value=pdf_path or "Not set", disabled=True)
col2.text_input("Markdown Path", value=md_path or "Not set", disabled=True)

st.divider()

st.subheader("⚙️ Chunk Settings")
c1, c2 = st.columns(2)
chunk_size = c1.number_input("Chunk Size", min_value=50, max_value=2000, value=150, step=10)
chunk_overlap = c2.number_input("Chunk Overlap", min_value=0, max_value=500, value=15, step=5)

st.divider()

if st.button("🚀 Run Analysis"):
    with st.spinner("Loading documents and analyzing chunks..."):
        try:
            pdf_loader = PyPDFLoader(pdf_path)
            pdf_docs   = pdf_loader.load()

            md_loader  = TextLoader(md_path, encoding="utf-8")
            md_docs    = md_loader.load()

            all_docs = pdf_docs + md_docs

            print("\t\t\tTotal loaded documents:", len(all_docs))

            st.success(f"✅ Total loaded documents: **{len(all_docs)}** (PDF: {len(pdf_docs)}, Markdown: {len(md_docs)})")

            splitters = {
                "CharacterTextSplitter": CharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                ),
                "RecursiveCharacterTextSplitter": RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                ),
                "TokenTextSplitter": TokenTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
            }

            results = []
            for name, splitter in splitters.items():
                result = analyze_chunks(name, splitter, all_docs, chunk_overlap)
                results.append(result)

            report_file = "chunk_report.txt"
            with open(report_file, "a", encoding="utf-8") as file:
                file.write("\n\n\t\tChunk Quality Comparison Report\n")
                for result in results:
                    file.write(f"\t\tSplitter: {result['name']}\n")
                    file.write(f"Total Chunks: {result['total_chunks']}\n")
                    file.write(f"Min Length: {result['min_length']}\n")
                    file.write(f"Max Length: {result['max_length']}\n")
                    file.write(f"Average Length: {result['avg_length']}\n\n\n")

            print("\nReport saved successfully as:", report_file)

            st.divider()

            st.subheader("📊 Splitter Comparison Summary")

            header_cols = st.columns([2, 1, 1, 1, 1])
            header_cols[0].markdown("**Splitter**")
            header_cols[1].markdown("**Total Chunks**")
            header_cols[2].markdown("**Min Length**")
            header_cols[3].markdown("**Max Length**")
            header_cols[4].markdown("**Avg Length**")

            st.markdown("---")

            for result in results:
                row = st.columns([2, 1, 1, 1, 1])
                row[0].markdown(f"🔹 `{result['name']}`")
                row[1].markdown(f"{result['total_chunks']}")
                row[2].markdown(f"{result['min_length']}")
                row[3].markdown(f"{result['max_length']}")
                row[4].markdown(f"{result['avg_length']}")

            st.divider()

            st.subheader("📈 Visual Comparison")

            import pandas as pd

            chart_data = pd.DataFrame({
                "Splitter": [r["name"] for r in results],
                "Total Chunks": [r["total_chunks"] for r in results],
                "Min Length": [r["min_length"] for r in results],
                "Max Length": [r["max_length"] for r in results],
                "Avg Length": [r["avg_length"] for r in results],
            }).set_index("Splitter")

            st.bar_chart(chart_data)

            st.divider()

            st.subheader("🔍 Detailed Chunk Explorer")

            tabs = st.tabs([f"🔹 {r['name']}" for r in results])

            for tab, result in zip(tabs, results):
                with tab:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Chunks", result["total_chunks"])
                    m2.metric("Min Length", result["min_length"])
                    m3.metric("Max Length", result["max_length"])
                    m4.metric("Avg Length", result["avg_length"])

                    st.markdown("#### 🗂️ First 3 Chunks Preview")

                    chunks = result["chunks"]
                    for i in range(min(3, result["total_chunks"])):
                        text = chunks[i].page_content
                        with st.expander(f"Chunk {i+1}"):
                            if len(text) > chunk_overlap:
                                main_part    = text[:-chunk_overlap]
                                overlap_part = text[-chunk_overlap:]
                                st.markdown("**Main Content:**")
                                st.text(main_part)
                                st.markdown("**🔁 Overlap Part:**")
                                st.code(overlap_part, language="text")
                            else:
                                st.text(text)

            st.divider()

            st.success(f"📝 Report saved successfully as: `{report_file}`")

        except Exception as e:
            st.error(f"❌ Error: {e}")


if __name__ == "__main__":
    pass