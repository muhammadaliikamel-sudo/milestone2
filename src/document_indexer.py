"""
document_indexer.py

This module demonstrates document indexing using LlamaIndex and ChromaDB.
It loads documents, creates embeddings, and stores them in a vector database.
"""

import os
from pathlib import Path
from typing import List, Optional

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb


# Configure settings
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
Settings.chunk_size = 512
Settings.chunk_overlap = 50


def get_project_paths() -> tuple[Path, Path]:
    """
    Get the paths for documents and index storage.

    Returns:
        tuple[Path, Path]: Documents path and index path.
    """
    # Get current file's directory
    current_dir = Path(__file__).parent
    project_root = current_dir.parent
    
    docs_path = project_root / "data" / "sample_docs"
    index_path = project_root / "data" / "index"
    
    return docs_path, index_path


def load_documents(docs_path: Path) -> List:
    """
    Load documents from a directory.

    Args:
        docs_path (Path): Path to documents directory.

    Returns:
        List: List of loaded documents.
    """
    print(f"\n📂 Loading documents from: {docs_path}")
    
    if not docs_path.exists():
        print(f"❌ Directory not found: {docs_path}")
        return []
    
    try:
        # Load all text files from directory
        reader = SimpleDirectoryReader(
            input_dir=str(docs_path),
            required_exts=[".txt"]
        )
        documents = reader.load_data()
        
        print(f"✅ Loaded {len(documents)} documents")
        
        # Display document info
        for idx, doc in enumerate(documents, 1):
            print(f"   {idx}. {doc.metadata.get('file_name', 'Unknown')} "
                  f"({len(doc.text)} characters)")
        
        return documents
    
    except Exception as e:
        print(f"❌ Error loading documents: {e}")
        return []


def create_index(
    documents: List,
    index_path: Path,
    collection_name: str = "milestone2_docs"
) -> Optional[VectorStoreIndex]:
    """
    Create a vector index from documents using ChromaDB.

    Args:
        documents (List): List of documents to index.
        index_path (Path): Path to store the index.
        collection_name (str): Name of the ChromaDB collection.

    Returns:
        Optional[VectorStoreIndex]: The created index, or None if failed.
    """
    if not documents:
        print("❌ No documents to index")
        return None
    
    print(f"\n🔧 Creating vector index...")
    print(f"   Index location: {index_path}")
    
    try:
        # Create index directory if it doesn't exist
        index_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        chroma_client = chromadb.PersistentClient(path=str(index_path))
        
        # Get or create collection
        chroma_collection = chroma_client.get_or_create_collection(
            name=collection_name
        )
        
        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Create storage context
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store
        )
        
        # Create index
        print("   Generating embeddings...")
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True
        )
        
        print("✅ Index created successfully!")
        return index
    
    except Exception as e:
        print(f"❌ Error creating index: {e}")
        return None


def load_existing_index(
    index_path: Path,
    collection_name: str = "milestone2_docs"
) -> Optional[VectorStoreIndex]:
    """
    Load an existing vector index from storage.

    Args:
        index_path (Path): Path where index is stored.
        collection_name (str): Name of the ChromaDB collection.

    Returns:
        Optional[VectorStoreIndex]: The loaded index, or None if failed.
    """
    print(f"\n📥 Loading existing index from: {index_path}")
    
    try:
        # Initialize ChromaDB client
        chroma_client = chromadb.PersistentClient(path=str(index_path))
        
        # Get collection
        chroma_collection = chroma_client.get_collection(name=collection_name)
        
        # Create vector store
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Load index
        index = VectorStoreIndex.from_vector_store(vector_store)
        
        print("✅ Index loaded successfully!")
        return index
    
    except Exception as e:
        print(f"❌ Error loading index: {e}")
        return None


def query_index(index: VectorStoreIndex, query: str, top_k: int = 3) -> None:
    """
    Query the index and display results.

    Args:
        index (VectorStoreIndex): The vector index to query.
        query (str): The search query.
        top_k (int): Number of results to retrieve.
    """
    print(f"\n🔍 Query: '{query}'")
    print("-" * 60)
    
    try:
        # Create query engine
        query_engine = index.as_query_engine(similarity_top_k=top_k)
        
        # Execute query
        response = query_engine.query(query)
        
        print(f"\n📝 Response:")
        print(response.response)
        
        # Display source nodes
        if hasattr(response, 'source_nodes') and response.source_nodes:
            print(f"\n📚 Retrieved {len(response.source_nodes)} relevant chunks:")
            for idx, node in enumerate(response.source_nodes, 1):
                score = node.score if hasattr(node, 'score') else 'N/A'
                file_name = node.metadata.get('file_name', 'Unknown')
                text_preview = node.text[:150] + "..." if len(node.text) > 150 else node.text
                
                print(f"\n   {idx}. Source: {file_name}")
                print(f"      Score: {score:.4f}" if isinstance(score, float) else f"      Score: {score}")
                print(f"      Text: {text_preview}")
    
    except Exception as e:
        print(f"❌ Error querying index: {e}")


def run_demo_queries(index: VectorStoreIndex) -> None:
    """
    Run demonstration queries on the index.

    Args:
        index (VectorStoreIndex): The vector index to query.
    """
    print("\n" + "=" * 60)
    print("🎯 Running Demo Queries")
    print("=" * 60)
    
    queries = [
        "What is Python?",
        "Who created Python?",
        "What is RAG?",
        "What are the benefits of machine learning?"
    ]
    
    for query in queries:
        query_index(index, query, top_k=2)
        print("\n" + "-" * 60)


if __name__ == "__main__":
    print("🚀 Document Indexing Demo - Milestone 2")
    print("=" * 60)
    
    # Get paths
    docs_path, index_path = get_project_paths()
    
    # Check if index already exists
    if (index_path / "chroma.sqlite3").exists():
        print("\n📌 Existing index found!")
        choice = input("Do you want to (r)eload existing or (c)reate new? [r/c]: ")
        
        if choice.lower() == 'r':
            index = load_existing_index(index_path)
        else:
            # Load and create new index
            documents = load_documents(docs_path)
            if documents:
                index = create_index(documents, index_path)
            else:
                print("❌ Cannot create index without documents")
                exit(1)
    else:
        # Create new index
        documents = load_documents(docs_path)
        if documents:
            index = create_index(documents, index_path)
        else:
            print("❌ Cannot create index without documents")
            exit(1)
    
    # Run demo queries if index was loaded/created successfully
    if index:
        run_demo_queries(index)
        
        # Interactive query
        print("\n💬 Want to try your own query?")
        custom_query = input("Enter your query (or press Enter to skip): ").strip()
        if custom_query:
            query_index(index, custom_query, top_k=3)
    
    print("\n✅ Demo completed!")