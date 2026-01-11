#  Milestone 2 — Understand RAG + Run Local LLM

##  Overview

This project is part of **AI Training Program – Phase 1**.
Milestone 2 focuses on understanding **Retrieval-Augmented Generation (RAG)** architecture and interacting with a **local Large Language Model (LLM)**.

The goal is to build a simple RAG system that can:
- Index documents into a vector database
- Retrieve relevant information based on queries
- Generate contextual answers using a local LLM

---

##  Learning Objectives

* Understand RAG architecture and its components
* Install and run a local LLM using Ollama
* Create document embeddings and vector storage
* Implement document retrieval
* Build a complete RAG pipeline

---

##  Project Structure

```
milestone-2-rag-basics/
│
├── src/
│   ├── __init__.py
│   ├── llm_interaction.py        # Interact with Ollama LLM
│   ├── document_indexer.py       # Index documents with ChromaDB
│   └── simple_rag.py              # Complete RAG pipeline
│
├── data/
│   ├── sample_docs/
│   │   ├── python_intro.txt
│   │   ├── ai_basics.txt
│   │   └── rag_explained.txt
│   └── index/                     # Auto-generated vector DB
│
├── docs/
│   └── rag_concepts_summary.md
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

##  Prerequisites

### 1. Install Ollama

**Download Ollama:**
- Visit: https://ollama.ai
- Download for your OS (Windows/Mac/Linux)
- Install and verify:

```bash
ollama --version
```

**Pull a model:**
```bash
# Recommended: Small and fast
ollama pull llama3.2

# Alternative: Good for coding
ollama pull deepseek-r1:1.5b

# Alternative: Balanced performance
ollama pull mistral
```

**Test the model:**
```bash
ollama run llama3.2
# Type: "Hello, how are you?"
# Type: /bye to exit
```

### 2. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## ▶ How to Run

### Script 1: LLM Interaction Test

Test connection to Ollama and basic LLM interaction:

```bash
python src/llm_interaction.py
```

**What it does:**
- Connects to Ollama
- Sends test prompts
- Displays responses
- Shows conversation example

---

### Script 2: Document Indexing

Index sample documents and test retrieval:

```bash
python src/document_indexer.py
```

**What it does:**
- Loads documents from `data/sample_docs/`
- Creates embeddings
- Stores in ChromaDB vector database
- Tests retrieval with sample queries

**Output:**
- Creates `data/index/` directory
- Stores vector database
- Shows retrieved documents

---

### Script 3: Complete RAG Pipeline

Run the full RAG system:

```bash
python src/simple_rag.py
```

**What it does:**
- Indexes documents
- Accepts user queries
- Retrieves relevant context
- Generates answers using LLM

**Example queries:**
- "What is Python?"
- "Who created Python?"
- "What is RAG?"
- "How does retrieval work?"

---

##  Key Concepts Implemented

### RAG Components:

1. **Documents**: Text files in `data/sample_docs/`
2. **Indexer**: Converts text to embeddings (LlamaIndex + sentence-transformers)
3. **Vector Store**: ChromaDB for similarity search
4. **Retriever**: Finds relevant document chunks
5. **Generator**: Ollama LLM generates contextual answers

### Technologies:

- **Ollama**: Local LLM runner (llama3.2, mistral, deepseek)
- **LlamaIndex**: RAG framework
- **ChromaDB**: Vector database
- **sentence-transformers**: Embedding model
- **Python 3.10+**: Programming language

---

##  Sample Documents

### `python_intro.txt`
Introduction to Python programming language, its history, and features.

### `ai_basics.txt`
Overview of Artificial Intelligence, machine learning, and key concepts.

### `rag_explained.txt`
Explanation of Retrieval-Augmented Generation architecture.

---

##  Clean Code Practices

* Type hints for all functions and variables
* Comprehensive docstrings (Google style)
* Error handling and logging
* Modular code organization
* Clear naming conventions
* Separation of concerns

---

##  Documentation

Detailed explanation of RAG concepts:
```
docs/rag_concepts_summary.md
```

---

##  Milestone Status

**Deliverables:**
- ✅ Discussion summary of RAG concepts
- ✅ Python script demonstrating LLM interaction
- ✅ Simple document indexing implementation
- ✅ Complete RAG pipeline

**Status:** Milestone 2 COMPLETE

---

##  Troubleshooting

### Issue: "Connection refused" when running scripts

**Solution:**
```bash
# Make sure Ollama is running
ollama serve

# In another terminal, test:
ollama list
```

### Issue: Model not found

**Solution:**
```bash
# Pull the model first
ollama pull llama3.2

# Verify it's installed
ollama list
```

### Issue: ChromaDB errors

**Solution:**
```bash
# Delete and recreate index
rm -rf data/index/
python src/document_indexer.py
```

### Issue: Import errors

**Solution:**
```bash
# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

---

## Next Steps

**Milestone 3: FastAPI + Document Management**
- Create REST API endpoints
- Implement POST /index (upload and index documents)
- Implement POST /search (retrieve documents)
- Prepare for Milestone 4 (full RAG integration)

---

##  Resources

- [Ollama Documentation](https://github.com/ollama/ollama)
- [LlamaIndex Guide](https://docs.llamaindex.ai/)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [RAG Concepts Summary](docs/rag_concepts_summary.md)

---

##  Author

**Muhammed Ali**
AI Training Program — Phase 1