<div align="center">
  <h1>🧠 RAG Architecture: From Scratch vs. LangChain Framework</h1>
  
  <p>
    <b>An in-depth, side-by-side exploration of building Retrieval-Augmented Generation (RAG) pipelines using core Python compared to utilizing the robust LangChain framework.</b>
  </p>

  <p>
    <a href="#-features">Features</a> •
    <a href="#-project-structure">Architecture</a> •
    <a href="#-getting-started">Installation & Usage</a> •
    <a href="#-comparison-from-scratch-vs-langchain">Comparison</a>
  </p>
</div>

---

## 🚀 Overview

Welcome to the ultimate dual-track Retrieval-Augmented Generation (RAG) repository! This project serves as a comprehensive guide and boilerplate for anyone looking to understand the intricate mechanics of RAG systems. It is divided into two distinct implementations:

1. **🔥 Core Python (Without Framework)**: A bare-metal, completely transparent RAG pipeline built from the ground up. This approach avoids heavy orchestration frameworks, offering full control over chunking, embedding, vector storage (FAISS), and LLM prompting.
2. **🦜🔗 LangChain (With Framework)**: A high-level, streamlined pipeline leveraging the power of LangChain. This demonstrates how frameworks can accelerate development, handle complex text splitting, and seamlessly integrate components.

Whether you're aiming for absolute customization and performance tuning, or seeking rapid ecosystem integration—this repository has you covered!

---

## ✨ Features

### 🛠️ Method 1: Core Python (Zero Framework)
- **Granular Control**: Custom PyPDF extraction and intelligent sliding window chunking to maintain context.
- **Pluggable Embeddings**: Easily toggle between local models (`sentence-transformers`) and API-backed embeddings (OpenAI).
- **Persistent Vector Store**: Lightweight, FAISS-based vector storage mapped with rich, persistent JSON metadata (filename, page numbers, chunks).
- **Robust Prompt Engineering**: Hardcoded, strictly grounded prompts to ensure the LLM answers *only* from ingested context, providing source citations.
- **No Dependency Bloat**: Minimal third-party libraries, leading to faster startup times and lower runtime overhead.

### 🧩 Method 2: LangChain Ecosystem
- **Rapid Prototyping**: Minimal lines of code resulting in a fully functioning RAG architecture.
- **Advanced Text Splitters**: Integrates LangChain's `RecursiveCharacterTextSplitter`.
- **Pre-built Chains**: Uses LangChain's conversational retrieval chains and LCEL (LangChain Expression Language).
- **Extensible**: Ready to plug-and-play with hundreds of integrations (different Vector DBs, LLMs, and memory tools).

---

## 📂 Project Structure

```text
📦 RAG-without-framework-and-with-framework-LangChain
├── 📁 data/                  # Shared directory for PDF documents to be ingested
├── 📄 main.py                # ENTRY POINT: Core Python RAG Pipeline
├── 📄 requirements.txt       # Dependencies for the Core Python implementation
│
├── 📁 src/                   # Core Python Logic (Without Framework)
│   ├── ⚙️ config.py          # API keys, path settings, & parameters
│   ├── 📥 ingestion.py       # PDF loading, parsing, and chunking logic
│   ├── 🧠 embedding.py       # Embedding generation wrappers (Local/OpenAI)
│   ├── 🗄️ vector_store.py    # FAISS vector database wrapper & metadata handling
│   └── 🤖 llm_client.py      # Direct OpenAI ChatCompletion calls & prompt formulation
│
└── 📁 langchain_rag/         # LangChain Implementation (With Framework)
    ├── 📁 data/              # LangChain-specific PDFs
    ├── 📄 main.py            # ENTRY POINT: LangChain RAG Pipeline
    └── 📄 requirements.txt   # LangChain-specific dependencies
```

---

## ⚖️ Comparison: From Scratch vs. LangChain

| Feature | 🛠️ Core Python | 🦜🔗 LangChain |
|---------|-----------------|----------------|
| **Control & Transparency** | Exceptional (You see every loop & variable) | Moderate (Abstracted behind classes) |
| **Development Speed** | Slower (Building custom wrappers) | Fast (Pre-built components) |
| **Overhead & Memory** | Very Low | Higher |
| **Custom Chunking Logic**| Fully Customizable sliding windows | Excellent pre-built algorithms |
| **Vendor Lock-in** | Zero | Tied to LangChain ecosystem patterns |
| **Best For** | Production microservices, learning inner workings, maximum efficiency | Rapid prototyping, complex agentic workflows |

---

## ⚡ Getting Started

### 1️⃣ Prerequisites
- Python 3.9+
- An OpenAI API Key (`OPENAI_API_KEY`)

### 2️⃣ Global Setup
Clone the repository:
```bash
git clone https://github.com/vansharora156/RAG-without-framework-and-with-framework-LangChain.git
cd RAG-without-framework-and-with-framework-LangChain
```

Set up your environment variables:
Create a `.env` file in the root and add your critical keys:
```env
OPENAI_API_KEY=sk-your-openai-api-key
```

### 3️⃣ Running: Core Python (Without Framework)
Navigate to the root directory and install dependencies:
```bash
pip install -r requirements.txt
```

Place your documents in `data/` and ingest them:
```bash
python main.py --ingest
```

Query your intelligent system:
```bash
python main.py --query "What is the core conclusion of the documents?"
```

### 4️⃣ Running: LangChain Framework
Navigate into the LangChain specific environment:
```bash
cd langchain_rag
pip install -r requirements.txt
```

Ensure your PDFs are in `langchain_rag/data/` and execute the pipeline:
```bash
python main.py
```
*(Check `main.py` arguments to run ingestion vs query in the LangChain context as per your design!)*

---

## 🔮 Future Enhancements
- [ ] Add Hybrid Search (Dense Vectors + BM25 Sparse Search) to both implementations.
- [ ] Integrate an open-source local LLM (e.g., Llama-3 via Ollama) to make the pipeline 100% offline.
- [ ] Build a sleek Streamlit or Gradio UI wrapper to interact with both RAG systems side-by-side.

---

<div align="center">
  <b>⭐ If you find this repository helpful, open-source educational, or inspiring, please give it a star! ⭐</b><br>
  Built with ❤️ by <a href="https://github.com/vansharora156">Vansh Arora</a>.
</div>
