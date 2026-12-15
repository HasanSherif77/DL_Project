<div align="center">

# 🤖 AI Code Assistant

**Code generation, code explanation, and voice-driven data analysis in one AI application.**

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![RAG](https://img.shields.io/badge/RAG-005B9A?style=for-the-badge)](#-how-it-works)
[![API](https://img.shields.io/badge/API-Backend-009688?style=for-the-badge)](#-repository-structure)

</div>

## 📌 Overview

**AI Code Assistant** is an NLP and Generative AI project combining a RAG-based coding assistant with voice-enabled data analysis. The project is designed to help users generate and understand code and work with structured data through natural language.

## ✨ Features

- **Code generation:** produce code from natural-language requests.
- **Code explanation:** explain existing code in accessible language.
- **Retrieval-augmented assistance:** use relevant retrieved context to support answers.
- **Voice input:** transcribe spoken requests.
- **Natural-language data analysis:** support data-oriented queries, including SQL-related workflows.
- **Modular backend:** separate routers and reusable modules.

## 📂 Repository Structure

```text
AI-Code-Assistant/
├── main.py
├── ingest_humaneval.py
├── modules/
├── routers/
├── static/
├── test_chat_api.py
├── test_explainer.py
├── test_rag.py
├── test_relevance.py
├── test_router.py
├── test_runner.py
└── test_transcriber.py
```

## 🔄 How It Works

```text
User request (text or voice)
          ↓
   Input processing
          ↓
  Task-specific routing
          ↓
Code generation / explanation / RAG / data analysis
          ↓
      AI response
```

The codebase also includes tests for chat, explanation, retrieval, routing, code execution, and transcription components.

## 🚀 Getting Started

```bash
git clone https://github.com/Paula737/AI-Code-Assistant.git
cd AI-Code-Assistant
```

Start with **`main.py`** for the application entry point and inspect the imported modules for dependencies and configuration. This repository does not currently show a root-level `requirements.txt` in the file listing reviewed, so avoid running unverified installation commands.

## 🧰 Topics & Technologies

`Python` · `Generative AI` · `LLMs` · `RAG` · `NLP` · `Speech Transcription` · `SQL` · `API Development`

## 👤 Author

**Paula Hanna** · [GitHub](https://github.com/Paula737)
