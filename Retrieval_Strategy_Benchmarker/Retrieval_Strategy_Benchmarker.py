import os
import pandas as pd
from dotenv import load_dotenv
import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.retrievers import MultiQueryRetriever

load_dotenv()

chroma_path = os.getenv("chroma_path")
embedding_model = os.getenv("embedding_model")
groq_api_key = os.getenv("groq_api_key")
groq_model = os.getenv("groq_model")

def save_results(retriever_name, retriever, query, db, all_results):
    print(f"\nRunning: {retriever_name}")
    print(f"Query: {query}")

    if retriever_name == "MultiQuery":
        docs = retriever.invoke(query)
        for doc in docs:
            content = doc.page_content[:250]
            source  = os.path.basename(doc.metadata.get("source", "Unknown"))
            all_results.append({
                "Retriever": retriever_name,
                "Query": query,
                "Source": source,
                "Score": "N/A",
                "Content": content
            })
    else:
        results = db.similarity_search_with_score(query, k=3)
        for doc, score in results:
            content = doc.page_content[:250]
            source  = os.path.basename(doc.metadata.get("source", "Unknown"))
            all_results.append({
                "Retriever": retriever_name,
                "Query": query,
                "Source": source,
                "Score": round(score, 4),
                "Content": content
            })

st.set_page_config(page_title="Retrieval Benchmark", layout="wide")
st.title("📡 Retrieval Strategy Benchmark")
st.markdown("Compare **Similarity**, **MMR**, and **MultiQuery** retrievers across multiple queries, powered by Chroma + Groq.")

st.divider()

st.subheader("🔧 Configuration (from .env)")
c1, c2, c3, c4 = st.columns(4)
c1.text_input("Chroma Path", value=chroma_path or "Not set", disabled=True)
c2.text_input("Embedding Model", value=embedding_model or "Not set", disabled=True)
c3.text_input("Groq Model", value=groq_model or "Not set", disabled=True)
c4.text_input("Groq API Key", value="••••••••" if groq_api_key else "Not set", disabled=True)

st.divider()

st.subheader("📝 Queries")
st.markdown("These are the default queries. Edit them below before running.")

default_queries = [
    "Why do we need LLMs?",
    "Explain DSA in few points",
    "What is objective of computer science?"
]

queries = []
for i, q in enumerate(default_queries):
    val = st.text_input(f"Query {i+1}", value=q, key=f"query_{i}")
    queries.append(val)

st.divider()

st.subheader("🚀 Run Benchmark")

if st.button("▶️ Run All Retrievers", key="run_btn"):
    with st.spinner("Loading embeddings and Chroma store..."):
        try:
            embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

            db = Chroma(
                persist_directory=chroma_path,
                embedding_function=embeddings
            )
            print("Chroma vector store loaded successfully")
            st.success("✅ Chroma vector store loaded successfully")

        except Exception as e:
            st.error(f"❌ Error loading Chroma/Embeddings: {e}")
            st.stop()

    with st.spinner("Setting up retrievers and LLM..."):
        try:
            similarity_retriever = db.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 3}
            )

            mmr_retriever = db.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 3, "fetch_k": 10}
            )

            llm = ChatGroq(
                api_key=groq_api_key,
                model=groq_model
            )

            multi_query_retriever = MultiQueryRetriever.from_llm(
                retriever=db.as_retriever(search_kwargs={"k": 3}),
                llm=llm
            )
            st.success("✅ All retrievers initialized")

        except Exception as e:
            st.error(f"❌ Error setting up retrievers: {e}")
            st.stop()

    all_results = []
    progress = st.progress(0, text="Running retrieval benchmark...")
    total_steps = len(queries) * 3
    step = 0

    for query in queries:
        save_results("Similarity", similarity_retriever, query, db, all_results)
        step += 1
        progress.progress(step / total_steps, text=f"Similarity → {query[:40]}...")

        save_results("MMR", mmr_retriever, query, db, all_results)
        step += 1
        progress.progress(step / total_steps, text=f"MMR → {query[:40]}...")

        save_results("MultiQuery", multi_query_retriever, query, db, all_results)
        step += 1
        progress.progress(step / total_steps, text=f"MultiQuery → {query[:40]}...")

    progress.empty()

    df = pd.DataFrame(all_results)
    df = df[["Retriever", "Query", "Source", "Score", "Content"]]

    df.to_csv("retrieval_benchmark_report.csv", index=False, encoding="utf-8")
    print("\nCSV report saved successfully")

    st.divider()

    st.subheader("📊 Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Results", len(df))
    m2.metric("Similarity Rows", len(df[df["Retriever"] == "Similarity"]))
    m3.metric("MMR Rows", len(df[df["Retriever"] == "MMR"]))
    m4.metric("MultiQuery Rows", len(df[df["Retriever"] == "MultiQuery"]))

    st.divider()

    st.subheader("📋 Full Results Table")

    retriever_filter = st.multiselect(
        "Filter by Retriever:",
        options=["Similarity", "MMR", "MultiQuery"],
        default=["Similarity", "MMR", "MultiQuery"],
        key="filter_retriever"
    )

    query_filter = st.multiselect(
        "Filter by Query:",
        options=queries,
        default=queries,
        key="filter_query"
    )

    filtered_df = df[
        df["Retriever"].isin(retriever_filter) &
        df["Query"].isin(query_filter)
    ]

    st.dataframe(filtered_df, use_container_width=True, height=400)

    st.divider()

    st.subheader("🔍 Detailed View by Retriever")
    tab1, tab2, tab3 = st.tabs(["📌 Similarity", "🔀 MMR", "🤖 MultiQuery"])

    def render_retriever_tab(tab, retriever_name):
        with tab:
            subset = df[df["Retriever"] == retriever_name]
            for query in queries:
                q_subset = subset[subset["Query"] == query]
                st.markdown(f"#### 🔎 {query}")
                if q_subset.empty:
                    st.info("No results.")
                else:
                    for _, row in q_subset.iterrows():
                        with st.expander(f"📄 {row['Source']}  |  Score: {row['Score']}"):
                            st.markdown(f"**Source:** `{row['Source']}`")
                            st.markdown(f"**Score:** `{row['Score']}`")
                            st.markdown("**Content Preview:**")
                            st.text(row["Content"])
                st.markdown("---")

    render_retriever_tab(tab1, "Similarity")
    render_retriever_tab(tab2, "MMR")
    render_retriever_tab(tab3, "MultiQuery")

    st.divider()

    st.subheader("💾 Download Report")
    csv_bytes = df.to_csv(index=False, encoding="utf-8").encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV Report",
        data=csv_bytes,
        file_name="retrieval_benchmark_report.csv",
        mime="text/csv",
        key="download_csv"
    )
    st.success("📝 Report also saved locally as: `retrieval_benchmark_report.csv`")

if __name__ == "__main__":
    pass
    