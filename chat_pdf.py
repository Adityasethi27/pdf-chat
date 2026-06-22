from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

# Load the embeddings model (same one used to build the DB)
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Connect to the existing ChromaDB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# The LLM that will answer questions
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Prompt that combines the retrieved context with the user's question
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer the user's question based ONLY on the context provided. If the answer isn't in the context, say so honestly."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])

print("PDF chat started. Type 'quit' to exit.\n")

while True:
    question = input("You: ")

    if question.lower() == "quit":
        break
    if not question.strip():
        continue

   # Step 1: Retrieve the 3 most relevant chunks
    relevant_chunks = vectorstore.similarity_search(question, k=3)

    # Step 2: Combine them into one context string
    context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])

    # Step 3: Send context + question to the LLM
    response = llm.invoke(prompt.format(context=context, question=question))

    print(f"\nAI: {response.content}")

    # Step 4: Show which pages the answer came from
    pages = sorted(set(chunk.metadata.get("page", "?") + 1 for chunk in relevant_chunks))
    print(f"Sources: page(s) {', '.join(str(p) for p in pages)}\n")