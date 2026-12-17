# Agentic RAG – Research Assistant

## Project Overview

Agentic RAG (Retrieval-Augmented Generation) is an AI-powered research assistant designed to help users explore, retrieve, and understand scientific research papers.

The system combines Retrieval-Augmented Generation (RAG) with an AI agent that can use a research-paper search tool to retrieve relevant information from a scientific document collection and generate context-aware answers.

## Key Features

- Scientific paper retrieval using semantic search.
- Agent-based question answering with a research retrieval tool.
- Context-aware answers grounded in retrieved research content.
- Integration with a vector database for document retrieval.
- Interactive web interface built with Streamlit.

## Technologies Used

- Python
- LangChain – AI agent and tool integration
- LlamaIndex – RAG pipeline and retrieval
- Ollama – Local language model and embedding model
- Qdrant Cloud – Vector database
- Streamlit – Web application interface

## System Architecture

1. Research documents are processed and divided into smaller text chunks.
2. Text embeddings represent the document chunks as vectors.
3. The vectors are stored in Qdrant Cloud.
4. A LangChain agent receives the user's question.
5. The agent can invoke the research retrieval tool.
6. LlamaIndex retrieves relevant research content.
7. The language model generates an answer based on the retrieved evidence.

## Research Areas

The research collection includes scientific materials related to:

- Materials Science
- Nanoscience and Nanotechnology
- Quantum Dots

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Research-Assistant-RAG
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama models

Install Ollama, then run:

```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

Make sure the Ollama service is running.

### 5. Configure environment variables

Create your own `.env` file:

```bash
cp .env.example .env
```

Add your Qdrant Cloud URL and API key to `.env`.

### 6. Run the application

```bash
streamlit run src/app.py
```

## Requirements

- Python
- Ollama
- Qdrant Cloud account and configured vector collection
- Internet connection for Qdrant Cloud access

**Note:** The research documents and private credentials are not included in this repository. Users need access to a compatible Qdrant collection containing the research document embeddings.

## Project Purpose

The project demonstrates how traditional RAG can be extended with an AI agent capable of using retrieval tools to support scientific research and knowledge exploration.

## Author

Abidinago Ayele

Applied Physics and Applied Mathematics
Adama Science and Technology University