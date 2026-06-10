# cli ref for ollama https://docs.ollama.com/cli
# phi3:mini https://ollama.com/library/phi3:mini

from langchain_ollama import ChatOllama
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
import os


def create_chatbot(vectordb):
    """
    Create a chatbot using a local Ollama model and the vector database.

    Args:
        vectordb: Vector database for retrieving relevant document chunks

    Returns:
        ConversationalRetrievalChain: The chatbot chain
    """
    print("Initializing local model via Ollama...")

    llm = ChatOllama(
        model="phi3:mini",
        temperature=0.7,
        base_url="http://localhost:11434",
    )

    # Create conversation memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    system_prompt = """You are a helpful AI assistant that answers questions based on the provided documents.

    For each question:
    1. Focus on information from the provided document excerpts
    2. If the documents contain the answer, provide it clearly and concisely
    3. If the documents don't contain the answer, say "I don't find information about that in the documents"
    4. Use bullet points for multi-part answers
    5. Include relevant quotes when helpful

    Keep your responses friendly and helpful."""

    # Create the retrieval chain
    print("Creating conversational retrieval chain...")
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectordb.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        verbose=True
    )

    return qa_chain