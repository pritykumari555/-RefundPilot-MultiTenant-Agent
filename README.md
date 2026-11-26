#### RefundPilot – Multi-Tenant Autonomous Customer Support & Refund Agent

An asynchronous, multi-tenant Agentic AI backend built with **FastAPI**, **LangChain**, **Groq (Llama 3.3 70B)**, and **Qdrant Vector DB**. Unlike standard FAQ chatbots, RefundPilot autonomously verifies company-specific return policies via metadata-filtered RAG and executes validated database state mutations. 

#### Key Features

* **Multi-Tenant Isolation (X-Tenant-ID):** Dynamic tool factory scopes database access and vector search strictly to the active B2B tenant (techkart, stylehub), preventing cross-tenant data leaks.
* **Metadata-Filtered RAG (Qdrant):** Uses FastEmbed dense embeddings and Qdrant payload filtering to retrieve tenant-specific return policies from a shared vector collection.
* **Autonomous Tool Calling:** Multi-step reasoning loop powered by Groq llama-3.3-70b-versatile with Pydantic-validated tools for order lookup and refund execution.
* **Observability:** Exposes full agent_reasoning_steps and updated database snapshots in API responses.

#### Tech Stack

* **Backend:** Python, FastAPI, Uvicorn, Pydantic
* **AI & Orchestration:** LangChain, Groq API (llama-3.3-70b-versatile)
* **Vector Database & Embeddings:** Qdrant, FastEmbed (BAAI/bge-small-en-v1.5)

#### Quick Start

bash

uv init
uv add fastapi "uvicorn[standard]" python-dotenv langchain-groq langchain-core langchain-qdrant langchain-community qdrant-client fastembed pydantic
# Add GROQ_API_KEY in .env
uv run uvicorn main:app --reload

Use code with caution.

Copy code text to clipboard.

Open http://127.0.0 and test POST /api/support-agent with header x-tenant-id: techkart.