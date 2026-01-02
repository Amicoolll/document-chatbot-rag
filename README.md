📄 Document Chatbot using Retrieval-Augmented Generation (RAG)

A production-ready Document Chatbot that allows users to upload PDF/DOCX documents and ask natural-language questions.
The chatbot answers strictly from the uploaded documents, with clear source citations, ensuring trustworthy and grounded responses.

🔗 Live Demo:
https://huggingface.co/spaces/amitcoolll/Chatbot-Documents

🚀 Features

Upload multiple PDF / DOCX documents

Semantic document understanding (not keyword matching)

Token-aware chunking with overlap

Vector search using embeddings

Retrieval-Augmented Generation (RAG) pipeline

Handles abbreviations & related terms automatically

Clarification for short or ambiguous queries

Chat-style user interface

Source-backed answers (file name + page number)

Fully deployed on Hugging Face Spaces using Docker

🧠 How It Works (High Level)

Document Parsing
Uploaded documents are parsed and converted into text.

Chunking
Text is split into overlapping token-based chunks to preserve context.

Embeddings
Each chunk is converted into a vector using OpenAI embeddings.

Vector Store
Embeddings are stored in ChromaDB for semantic retrieval.

Query Understanding
User questions are semantically rewritten to improve recall.

Retrieval + Answering
Relevant chunks are retrieved and passed to the LLM, which answers using only document context and provides citations.

🛠 Tech Stack

Python

Streamlit

OpenAI (Embeddings + GPT-3.5)

ChromaDB (Vector Database)

Retrieval-Augmented Generation (RAG)

Docker

Hugging Face Spaces
