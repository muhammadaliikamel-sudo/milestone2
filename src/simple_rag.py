"""
simple_rag.py

This module demonstrates a complete RAG (Retrieval-Augmented Generation) pipeline.
It combines document retrieval with LLM generation using Ollama.
"""

import os
from pathlib import Path
from typing import Optional

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb


def setup_rag_system(
    docs_path: Path,
    index_path: Path,
    model: str = "llama3.2",
    collection_name: str = "milestone2_rag"
) -> tuple[Optional[VectorStoreIndex], Optional[Ollama]]:
    """
    Set up the complete RAG system with embeddings, vector store, and LLM.

    Args:
        docs_path (Path): Path to documents directory.
        index_path (Path): Path to store the index.
        model (str): Ollama model name.
        collection_name (str): ChromaDB collection name.

    Returns:
        tuple[Optional[VectorStoreIndex], Optional[Ollama]]: Index and LLM instance.
    """
    print("🔧 Setting up RAG system...")
    print("=" * 60)
    
    try:
        # Configure embedding model
        print("\n1️⃣ Configuring embedding model...")
        embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        Settings.embed_model = embed_model
        Settings.chunk_size = 512
        Settings.chunk_overlap = 50
        print("   ✅ Embedding model configured")
        
        # Configure LLM
        print("\n2️⃣ Configuring Ollama LLM...")
        llm = Ollama(
            model=model,
            request_timeout=120.0,
            temperature=0.7
        )
        Settings.llm = llm
        print(f"   ✅ LLM configured (model: {model})")
        
        # Load or create index
        print("\n3️⃣ Setting up vector index...")
        
        # Check if index exists
        if (index_path / "chroma.sqlite3").exists():
            print("   📥 Loading existing index...")
            
            # Initialize ChromaDB
            chroma_client = chromadb.PersistentClient(path=str(index_path))
            chroma_collection = chroma_client.get_collection(name=collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            
            # Load index
            index = VectorStoreIndex.from_vector_store(vector_store)
            print("   ✅ Index loaded")
        else:
            print("   📂 Creating new index...")
            
            # Load documents
            if not docs_path.exists():
                print(f"   ❌ Documents directory not found: {docs_path}")
                return None, None
            
            reader = SimpleDirectoryReader(
                input_dir=str(docs_path),
                required_exts=[".txt"]
            )
            documents = reader.load_data()
            print(f"   📄 Loaded {len(documents)} documents")
            
            # Create index directory
            index_path.mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB
            chroma_client = chromadb.PersistentClient(path=str(index_path))
            chroma_collection = chroma_client.get_or_create_collection(
                name=collection_name
            )
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            
            # Create storage context
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store
            )
            
            # Create index
            print("   🔄 Generating embeddings and creating index...")
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                show_progress=True
            )
            print("   ✅ Index created")
        
        print("\n✅ RAG system setup complete!")
        return index, llm
    
    except Exception as e:
        print(f"\n❌ Error setting up RAG system: {e}")
        return None, None


def rag_query(
    index: VectorStoreIndex,
    query: str,
    top_k: int = 3,
    verbose: bool = True
) -> str:
    """
    Execute a RAG query: retrieve relevant documents and generate answer.

    Args:
        index (VectorStoreIndex): The vector index.
        query (str): User's question.
        top_k (int): Number of documents to retrieve.
        verbose (bool): Whether to show detailed information.

    Returns:
        str: Generated answer.
    """
    if verbose:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 60)
    
    try:
        # Create query engine
        query_engine = index.as_query_engine(
            similarity_top_k=top_k,
            response_mode="compact"
        )
        
        # Execute query
        response = query_engine.query(query)
        
        if verbose:
            # Display retrieved sources
            if hasattr(response, 'source_nodes') and response.source_nodes:
                print(f"\n📚 Retrieved {len(response.source_nodes)} relevant chunks:")
                for idx, node in enumerate(response.source_nodes, 1):
                    file_name = node.metadata.get('file_name', 'Unknown')
                    score = node.score if hasattr(node, 'score') else 'N/A'
                    text_preview = node.text[:100] + "..." if len(node.text) > 100 else node.text
                    
                    print(f"\n   {idx}. {file_name}")
                    if isinstance(score, float):
                        print(f"      Relevance: {score:.4f}")
                    print(f"      Preview: {text_preview}")
            
            # Display answer
            print(f"\n💡 Answer:")
            print("-" * 60)
            print(response.response)
            print("-" * 60)
        
        return response.response
    
    except Exception as e:
        error_msg = f"Error executing query: {e}"
        if verbose:
            print(f"❌ {error_msg}")
        return error_msg


def run_demo_queries(index: VectorStoreIndex) -> None:
    """
    Run a series of demonstration queries.

    Args:
        index (VectorStoreIndex): The vector index.
    """
    print("\n" + "=" * 60)
    print("🎯 RAG Demo - Sample Queries")
    print("=" * 60)
    
    demo_queries = [
        "What is Python and who created it?",
        "Explain what machine learning is.",
        "What are the benefits of using RAG?",
        "What is the difference between AI and machine learning?"
    ]
    
    for idx, query in enumerate(demo_queries, 1):
        print(f"\n{'='*60}")
        print(f"Demo Query {idx}/{len(demo_queries)}")
        print(f"{'='*60}")
        rag_query(index, query, top_k=2)
        
        if idx < len(demo_queries):
            input("\nPress Enter to continue to next query...")


def interactive_rag(index: VectorStoreIndex) -> None:
    """
    Start an interactive RAG session.

    Args:
        index (VectorStoreIndex): The vector index.
    """
    print("\n" + "=" * 60)
    print("💬 Interactive RAG Session")
    print("=" * 60)
    print("\nAsk questions about Python, AI, or RAG!")
    print("Type 'quit' or 'exit' to end the session.\n")
    
    while True:
        # Get user query
        user_query = input("Your question: ").strip()
        
        # Check for exit
        if user_query.lower() in ['quit', 'exit', 'bye']:
            print("\n👋 Goodbye!")
            break
        
        if not user_query:
            continue
        
        # Execute RAG query
        rag_query(index, user_query, top_k=3)


if __name__ == "__main__":
    print("🚀 Simple RAG System - Milestone 2")
    print("=" * 60)
    
    # Get paths
    current_dir = Path(__file__).parent
    project_root = current_dir.parent
    docs_path = project_root / "data" / "sample_docs"
    index_path = project_root / "data" / "index"
    
    # Setup RAG system
    index, llm = setup_rag_system(
        docs_path=docs_path,
        index_path=index_path,
        model="llama3.2"
    )
    
    if not index or not llm:
        print("\n❌ Failed to setup RAG system. Exiting...")
        exit(1)
    
    # Main menu
    while True:
        print("\n" + "=" * 60)
        print("Main Menu")
        print("=" * 60)
        print("1. Run demo queries")
        print("2. Interactive mode")
        print("3. Single query")
        print("4. Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            run_demo_queries(index)
        
        elif choice == '2':
            interactive_rag(index)
        
        elif choice == '3':
            query = input("\nEnter your question: ").strip()
            if query:
                rag_query(index, query, top_k=3)
        
        elif choice == '4':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid option. Please select 1-4.")
    
    print("\n✅ RAG system demo completed!")