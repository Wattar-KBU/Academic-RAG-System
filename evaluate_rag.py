import os
import time
import glob
import getpass
import pandas as pd
import matplotlib.pyplot as plt
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Import your actual project modules
from vector_store import get_embedding_model, retrieve_relevant_chunks
from llm_engine import generate_grounded_response

# 1. Configuration
PDF_FOLDER = "test_docs"

# Update these questions and expected_page numbers (1-indexed to match your ingestion metadata)
EVAL_DATASET = [
    # 1. From Internship Directive (Staj Uygulama Yönergesi)
    {"question": "What is the minimum total number of working days required for summer internship?", "expected_page": 2},
    {"question": "What documents must a student submit after completing the internship?", "expected_page": 4},

    # 2. From Student Disciplinary Procedure (Öğrenci Disiplin Soruşturması Prosedürü)
    {"question": "Within how many days must a disciplinary investigation be completed?", "expected_page": 1},
    {"question": "What are the disciplinary penalties for cheating in an exam?", "expected_page": 2},

    # 3. From Exam Rules (Sınavlarda Uyulacak Kurallar)
    {"question": "How many minutes before the exam must students be present in the exam hall?", "expected_page": 1},
    {"question": "Are mobile phones or smart watches allowed during the examination?", "expected_page": 1},
]

# 2. Experimental Hyperparameter Configurations (Comparing Chunk Size, Top-K, and MMR vs Similarity)
CONFIGS = [
    {"name": "Config A (Small + Sim)", "chunk_size": 400, "chunk_overlap": 50, "top_k": 3, "use_mmr": False},
    {"name": "Config B (Balanced + MMR)", "chunk_size": 800, "chunk_overlap": 150, "top_k": 4, "use_mmr": True},
    {"name": "Config C (Large + MMR)", "chunk_size": 1500, "chunk_overlap": 300, "top_k": 5, "use_mmr": True},
]


def load_all_pdfs(folder):
    docs = []
    pdf_files = glob.glob(os.path.join(folder, "*.pdf"))
    for file_path in pdf_files:
        loader = PyPDFLoader(file_path)
        loaded_pages = loader.load()
        for doc in loaded_pages:
            doc.metadata["source_file"] = os.path.basename(file_path)
            doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
        docs.extend(loaded_pages)
    return docs, len(pdf_files)


def run_experiments():
    raw_docs, num_files = load_all_pdfs(PDF_FOLDER)
    if not raw_docs:
        print(f"Error: No PDF files found in '{PDF_FOLDER}' folder!")
        return

    # Prompt for API Key securely at runtime (just like your Streamlit UI)
    api_key = getpass.getpass("Enter your Gemini API Key (hidden input, press Enter): ").strip()
    if not api_key:
        print("Error: API Key cannot be empty!")
        return

    print(f"\nLoaded {num_files} PDF files with {len(raw_docs)} total pages.")
    print("Loading HuggingFace Multilingual Embedding Model...")
    embeddings = get_embedding_model()
    results = []

    for cfg in CONFIGS:
        print(f"\n--- Running {cfg['name']} ---")

        # 1. Text Chunking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"]
        )
        chunks = splitter.split_documents(raw_docs)
        avg_chunk_len = sum(len(c.page_content) for c in chunks) / len(chunks)

        # 2. Build FAISS index and measure indexing time
        t0 = time.time()
        vector_db = FAISS.from_documents(chunks, embeddings)
        index_time = time.time() - t0

        hits = 0
        retrieval_times = []
        e2e_times = []

        for item in EVAL_DATASET:
            q = item["question"]
            expected_page = item["expected_page"]

            # 3. Measure retrieval latency using your project's MMR/Similarity retriever
            t_ret_start = time.time()
            retrieved_docs = retrieve_relevant_chunks(
                vector_db, query=q, k=cfg["top_k"], use_mmr=cfg["use_mmr"]
            )
            t_ret = (time.time() - t_ret_start) * 1000  # milliseconds
            retrieval_times.append(t_ret)

            # Check Retrieval Hit Rate (Recall@K)
            retrieved_pages = [d.metadata.get("page_number", -1) for d in retrieved_docs]
            if expected_page in retrieved_pages:
                hits += 1

            # 4. Measure End-to-End generation time with Gemini
            t_e2e_start = time.time()
            _ = generate_grounded_response(api_key, q, retrieved_docs)
            t_e2e = time.time() - t_e2e_start
            e2e_times.append(t_e2e)

            # Small pause to respect Gemini free-tier rate limits
            time.sleep(1.5)

        hit_rate = (hits / len(EVAL_DATASET)) * 100
        avg_ret_ms = sum(retrieval_times) / len(retrieval_times)
        avg_e2e_s = sum(e2e_times) / len(e2e_times)

        results.append({
            "Configuration": cfg["name"],
            "Chunk Size": cfg["chunk_size"],
            "Top-K": cfg["top_k"],
            "Search Type": "MMR" if cfg["use_mmr"] else "Similarity",
            "Total Chunks": len(chunks),
            "Avg Chunk Chars": round(avg_chunk_len, 1),
            "Index Time (s)": round(index_time, 2),
            "Retrieval Hit Rate (%)": round(hit_rate, 1),
            "Retrieval Latency (ms)": round(avg_ret_ms, 2),
            "E2E Response Time (s)": round(avg_e2e_s, 2),
        })

    # Save results to CSV and display table
    df = pd.DataFrame(results)
    print("\n=== FINAL EXPERIMENTAL RESULTS ===")
    print(df.to_string(index=False))
    df.to_csv("experiment_results.csv", index=False)

    # Generate high-resolution dual-axis chart
    fig, ax1 = plt.subplots(figsize=(9, 5))

    x = range(len(df))
    bars = ax1.bar(
        x,
        df["Retrieval Hit Rate (%)"],
        width=0.4,
        color="#2b5c8f",
        label="Retrieval Hit Rate (%)",
    )
    ax1.set_ylabel("Retrieval Hit Rate (%)", color="#2b5c8f", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["Configuration"], fontsize=10)

    for bar in bars:
        yval = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{yval}%",
            ha="center",
            fontweight="bold",
        )

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        df["E2E Response Time (s)"],
        color="#d9534f",
        marker="o",
        linewidth=2.5,
        label="E2E Response Time (s)",
    )
    ax2.set_ylabel("Avg Response Time (seconds)", color="#d9534f", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(df["E2E Response Time (s)"]) * 1.4)

    plt.title(
        "Impact of Chunking, Top-K & MMR on Retrieval Accuracy and Latency",
        fontsize=12,
        fontweight="bold",
        pad=15,
    )
    fig.tight_layout()
    plt.savefig("rag_performance_chart.png", dpi=300)
    print("\nSaved table to 'experiment_results.csv' and chart to 'rag_performance_chart.png'!")


if __name__ == "__main__":
    run_experiments()