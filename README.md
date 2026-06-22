# PDF Chat — RAG-Powered Document Q&A

A command-line application that lets you ask questions about any PDF and get answers grounded in the document's actual content, with page citations. Built with LangChain, ChromaDB, and Google's Gemini models.

## What it does

You give it a PDF. It reads the document, breaks it into chunks, converts each chunk into a vector embedding, and stores those vectors in a local database. When you ask a question, it finds the most relevant chunks by meaning (not keyword matching) and feeds them to an LLM to generate an answer — citing the exact pages the answer came from.

This is **Retrieval-Augmented Generation (RAG)**: instead of hoping the AI already knows the answer, the system retrieves the relevant source material first and grounds the response in it.

## Example

```
You: what does with_structured_output do?

AI: with_structured_output() takes a normal llm and returns a new version
of it that is guaranteed to answer in a specific shape. Behind the scenes,
LangChain reads a Pydantic class, builds instructions for the AI, forces
the output into that structure, and parses it automatically.

Sources: page(s) 7, 11
```


## How it works

The system runs in two stages:

**Build stage (`build_db.py`)** — runs once per document
1. `PyPDFLoader` reads the PDF page by page
2. `RecursiveCharacterTextSplitter` breaks pages into 1000-character chunks with 200-character overlap
3. `GoogleGenerativeAIEmbeddings` converts each chunk into a vector
4. `Chroma` stores the vectors in a persistent local database

**Query stage (`chat_pdf.py`)** — runs every question
1. The question is embedded into a vector
2. ChromaDB returns the 3 most semantically similar chunks
3. Those chunks plus the question are sent to `gemini-2.5-flash`
4. The answer is printed along with the source page numbers

## Tech stack

- **LangChain** — orchestration framework
- **ChromaDB** — local vector database
- **Google Gemini** — `gemini-embedding-001` for embeddings, `gemini-2.5-flash` for generation
- **PyPDF** — PDF parsing

## Setup

```bash
# Clone and enter the project
git clone https://github.com/Adityasethi27/pdf-chat.git
cd pdf-chat

# Create a virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install langchain langchain-google-genai langchain-community chromadb pypdf python-dotenv

# Add your Gemini API key
echo "GEMINI_API_KEY=your_key_here" > .env

# Add your document and build the database
# (place your PDF in the folder, named document.pdf)
python build_db.py

# Start chatting
python chat_pdf.py
```

## What I learned building this

- How embeddings turn text into vectors that capture meaning, enabling semantic search
- The full RAG pipeline: load → chunk → embed → store → retrieve → generate
- Why chunk overlap matters (preserving context across chunk boundaries)
- Debugging vector databases: a corrupted DB from a failed run must be deleted and rebuilt, not reused