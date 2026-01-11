"""
llm_interaction.py

This module demonstrates basic interaction with a local LLM using Ollama.
"""

from typing import Optional
import ollama


def test_ollama_connection() -> bool:
    """
    Test if Ollama is running and accessible.

    Returns:
        bool: True if connection successful, False otherwise.
    """
    try:
        # List available models
        models = ollama.list()
        print("✅ Successfully connected to Ollama!")
        print(f"Available models: {len(models.get('models', []))}")
        return True
    except Exception as e:
        print(f"❌ Failed to connect to Ollama: {e}")
        print("\nMake sure Ollama is running:")
        print("  - Run: ollama serve")
        print("  - Or start Ollama application")
        return False


def send_prompt(
    prompt: str,
    model: str = "llama3.2",
    system_message: Optional[str] = None
) -> str:
    """
    Send a prompt to the LLM and get a response.

    Args:
        prompt (str): The user's question or prompt.
        model (str): The model to use (default: llama3.2).
        system_message (Optional[str]): System message to set context.

    Returns:
        str: The LLM's response.
    """
    try:
        messages = []
        
        # Add system message if provided
        if system_message:
            messages.append({
                "role": "system",
                "content": system_message
            })
        
        # Add user prompt
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        # Get response from Ollama
        response = ollama.chat(
            model=model,
            messages=messages
        )
        
        return response['message']['content']
    
    except Exception as e:
        return f"Error: {e}"


def interactive_chat(model: str = "llama3.2") -> None:
    """
    Start an interactive chat session with the LLM.

    Args:
        model (str): The model to use (default: llama3.2).
    """
    print(f"\n💬 Starting interactive chat with {model}")
    print("Type 'quit' or 'exit' to end the session.\n")
    
    conversation_history = []
    
    while True:
        # Get user input
        user_input = input("You: ").strip()
        
        # Check for exit commands
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Add user message to history
        conversation_history.append({
            "role": "user",
            "content": user_input
        })
        
        try:
            # Get response from LLM
            response = ollama.chat(
                model=model,
                messages=conversation_history
            )
            
            assistant_message = response['message']['content']
            
            # Add assistant response to history
            conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })
            
            # Display response
            print(f"\nAssistant: {assistant_message}\n")
        
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def demonstrate_llm_capabilities(model: str = "llama3.2") -> None:
    """
    Demonstrate various LLM capabilities with example prompts.

    Args:
        model (str): The model to use (default: llama3.2).
    """
    print(f"\n🎯 Demonstrating LLM Capabilities with {model}\n")
    print("=" * 60)
    
    # Example 1: Simple question
    print("\n1️⃣ Simple Question")
    print("-" * 60)
    prompt1 = "What is Python programming language?"
    print(f"Prompt: {prompt1}")
    response1 = send_prompt(prompt1, model)
    print(f"Response: {response1}\n")
    
    # Example 2: With system message
    print("\n2️⃣ With System Context")
    print("-" * 60)
    system_msg = "You are a helpful AI assistant that gives concise answers."
    prompt2 = "Explain what machine learning is in one sentence."
    print(f"System: {system_msg}")
    print(f"Prompt: {prompt2}")
    response2 = send_prompt(prompt2, model, system_msg)
    print(f"Response: {response2}\n")
    
    # Example 3: Code generation
    print("\n3️⃣ Code Generation")
    print("-" * 60)
    prompt3 = "Write a Python function to calculate factorial."
    print(f"Prompt: {prompt3}")
    response3 = send_prompt(prompt3, model)
    print(f"Response: {response3}\n")
    
    print("=" * 60)


if __name__ == "__main__":
    print("🚀 LLM Interaction Demo - Milestone 2")
    print("=" * 60)
    
    # Test connection
    if not test_ollama_connection():
        exit(1)
    
    # Demonstrate capabilities
    demonstrate_llm_capabilities()
    
    # Start interactive chat
    start_chat = input("\n💬 Would you like to start an interactive chat? (y/n): ")
    if start_chat.lower() in ['y', 'yes']:
        interactive_chat()
    
    print("\n✅ Demo completed!")