# Multi Agentic Pipelines (Nawaloka Hospital AI)

> **LangGraph-based multi-agent system with 4-tier memory, CRM integration, RAG knowledge base, and real-time web search**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-green.svg)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-teal.svg)](https://fastapi.tiangolo.com/)
[![LangFuse](https://img.shields.io/badge/LangFuse-Observability-orange.svg)](https://langfuse.com/)

---

## Architecture

```mermaid
flowchart TD
    U[User Message] --> G[graph.invoke AgentState]
    G --> R[recall_node<br/>Load ST turns + LT facts into state]
    R --> S[supervisor_node<br/>LLM classifies intent &#40;1 or more routes&#41;]
    S -.fan-out.-> A[admin_agent<br/>CRM: appointments, doctor search]
    S -.fan-out.-> C[clinical_agent<br/>RAG: hospital KB + patient history]
    S -.fan-out.-> D[direct_agent<br/>Greetings, web search, memory recall]
    A --> M[merge_responses<br/>Fan-in: combine outputs &#40;or pass-through&#41;]
    C --> M
    D --> M
    M --> SM[save_memory<br/>Store turns + distill long-term facts]
    SM --> AR[AgentResponse]
```

---

## Project Structure

```
Multi Agentic Pipelines/
|
+-- src/
|   +-- agents/                          # LangGraph orchestration
|   |   +-- orchestrator.py              # StateGraph: 7 nodes, conditional edges, fan-out
|   |   +-- state.py                     # AgentState TypedDict (shared conveyor belt)
|   |   +-- router.py                    # LLM intent classifier (multi-route support)
|   |   +-- prompts/
|   |       +-- agent_prompts.py         # All prompts: base, router, 3 agents, merge
|   |   +-- tools/
|   |       +-- crm_tool.py             # Supabase CRM (patients, doctors, bookings)
|   |       +-- rag_tool.py             # Qdrant KB with CAG cache + CRAG
|   |       +-- web_search_tool.py      # Tavily real-time search
|   |
|   +-- api/                             # FastAPI async API
|   |   +-- main.py                      # 6 endpoints (chat, stream, health, graph, memory)
|   |   +-- schemas.py                   # Pydantic request/response models
|   |   +-- run.py                       # Uvicorn launcher
|   |
|   +-- memory/                          # 4-tier memory system
|   |   +-- st_store.py                  # Short-term: Supabase ring buffer
|   |   +-- lt_store.py                  # Long-term: pgvector semantic facts
|   |   +-- episodic_store.py            # Episodic: full conversation snapshots
|   |   +-- procedural_store.py          # Procedural: step-by-step workflows
|   |   +-- memory_ops.py               # Distiller + Recaller (token-budgeted)
|   |   +-- schemas.py                   # ConversationTurn, MemoryFact, Episode
|   |   +-- prompts.py                   # Distillation + recall prompts
|   |
|   +-- services/                        # Domain services
|   |   +-- chat_service/                # CAG cache, CRAG pipeline, RAG chain
|   |   +-- crm_service/                 # Supabase CRM queries
|   |   +-- ingest_service/              # Document chunking + Qdrant indexing
|   |
|   +-- infrastructure/                  # Cross-cutting concerns
|       +-- config.py                    # Environment + model config
|       +-- observability.py             # LangFuse tracing + prompt management
|       +-- llm/                         # LLM + embedding factories
|       +-- db/                          # Supabase, Qdrant, SQLAlchemy clients
|       +-- log.py                       # Loguru setup
|
+-- notebooks/
|   +-- 01_routing_memory_and_tools.ipynb   # Deep dive: routing, 4 memory tiers, tools
|   +-- 02_multi_agent_langgraph.ipynb      # LangGraph: graph viz, state, streaming, fan-out
|
+-- scripts/
|   +-- seed_crm_unified.py              # Seed Supabase with patients, doctors, bookings
|   +-- ingest_to_qdrant.py              # Ingest hospital docs to Qdrant
|   +-- seed_procedures.py               # Seed procedural memory workflows
|   +-- test_langgraph.py                # 7-turn multi-agent conversation test
|
+-- docs/
|   +-- LangGraph Comparison.docx        # Full Week 7 vs Week 10 comparison + changelog
|   +-- Week 10 | Slides.pdf             # Teaching deck
|
+-- requirements.txt
+-- .env                                 # Secrets (not committed)
+-- .env.example                         # Template
```

---

## Key Components

### LangGraph StateGraph

| Node | What It Does | Key Files |
|------|-------------|-----------|
| `recall` | Loads ST turns + LT facts into AgentState | `memory_ops.py` |
| `supervisor` | LLM classifies intent into 1-3 routes | `router.py` |
| `admin_agent` | CRM operations (appointments, doctors) | `crm_tool.py` |
| `clinical_agent` | RAG KB + patient medical history | `rag_tool.py` |
| `direct_agent` | Greetings, web search, memory recall | `web_search_tool.py` |
| `merge_responses` | Combines parallel agent outputs | `orchestrator.py` |
| `save_memory` | Stores turns + distills LT facts | `memory_ops.py` |

### Memory System (4 Tiers)

| Tier | Storage | Purpose |
|------|---------|---------|
| **Short-Term** | Supabase (`st_turns`) | Recent conversation turns (ring buffer) |
| **Long-Term Semantic** | Supabase + pgvector | Distilled facts (medications, allergies) |
| **Episodic** | Supabase + pgvector | Full conversation snapshots with summaries |
| **Procedural** | JSON + embeddings | Step-by-step workflows (booking, triage) |

### Tools

| Tool | Backend | Capabilities |
|------|---------|-------------|
| **CRM** | Supabase (PostgreSQL) | Patient lookup, doctor search, booking CRUD |
| **RAG** | Qdrant Cloud | CAG cache (semantic dedup) + CRAG (corrective retrieval) |
| **Web Search** | Tavily API | Real-time hospital info (hours, directions) |

### Prompt Management

All 13 prompts are managed via **LangFuse** with local fallbacks:

| Prompt | Purpose |
|--------|---------|
| `nawaloka-agent-system` | Base persona (all agents inherit this) |
| `nawaloka-router-system/user` | Intent classification + multi-route |
| `nawaloka-admin-agent` | Admin agent persona |
| `nawaloka-clinical-agent` | Clinical agent persona |
| `nawaloka-direct-agent` | Concierge persona |
| `nawaloka-merge-synthesiser` | Multi-route response merger |
| `nawaloka-synthesiser-system/user` | Single-route synthesis (Week 7 compat) |
| `nawaloka-distill-system/user` | Memory fact extraction |
| `nawaloka-recall-system/user` | Memory recall formatting |

---

## Quick Start

### 1. Environment

```bash
cp .env.example .env
# Fill in: OPENAI_API_KEY, SUPABASE_URL, SUPABASE_KEY,
#          QDRANT_URL, QDRANT_API_KEY, TAVILY_API_KEY,
#          LANGFUSE_SECRET_KEY, LANGFUSE_PUBLIC_KEY
```

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Seed Data

```bash
cd src
python ../scripts/init_supabase.py        # Create tables
python ../scripts/seed_crm_unified.py     # Seed patients, doctors, bookings
python ../scripts/ingest_to_qdrant.py     # Ingest hospital docs to Qdrant
python ../scripts/seed_procedures.py      # Seed procedural memory
```

### 4. Run Notebooks

```bash
jupyter notebook notebooks/
# Start with 01_routing_memory_and_tools.ipynb
# Then 02_multi_agent_langgraph.ipynb
```

### 5. Run API Server

```bash
python -m src.api.run
# Or: uvicorn src.api.main:app --reload --port 8000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send message, get AI response (async `graph.ainvoke`) |
| `POST` | `/chat/stream` | SSE stream: node-by-node state updates via `graph.astream` |
| `GET` | `/health` | Liveness check + tool availability |
| `GET` | `/graph` | LangGraph topology (Mermaid + structured nodes/edges) |
| `GET` | `/memory/{user_id}` | Inspect long-term semantic facts |
| `POST` | `/memory/clear` | Clear a session's short-term memory |

### Example

```bash
# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_message": "Who are the cardiologists?", "user_id": "94781030736", "session_id": "demo"}'

# Stream (SSE)
curl -N http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"user_message": "What cardiac services does the hospital offer?", "user_id": "94781030736", "session_id": "demo"}'

# Health
curl http://localhost:8000/health

# Graph topology
curl http://localhost:8000/graph
```

---

## External Services

| Service | Purpose | Free Tier |
|---------|---------|-----------|
| [Supabase](https://supabase.com) | PostgreSQL + pgvector (CRM + memory) | Yes |
| [Qdrant Cloud](https://qdrant.tech) | Vector DB (RAG knowledge base + CAG cache) | Yes (1GB) |
| [OpenAI](https://openai.com) | GPT-4o-mini (routing), Gemini (synthesis), embeddings | Pay-per-use |
| [Tavily](https://tavily.com) | Real-time web search | 1000 free searches/mo |
| [LangFuse](https://langfuse.com) | Tracing, cost tracking, prompt versioning | Free (hobby) |

---

## Course Context

This codebase is **Week 10** of the AI Engineer Essentials bootcamp:

| Week | Topic | Approach |
|------|-------|----------|
| 6 | Agentic design patterns | From scratch |
| 7 | Memory + routing + multi-agent | From scratch |
| 9 | LangGraph fundamentals (Week 6 patterns) | LangGraph |
| **10** | **Multi-agent system (Week 7 rebuilt)** | **LangGraph** |

See `docs/LangGraph Comparison.docx` for a detailed file-by-file comparison of Week 7 vs Week 10.

---

## Observability

Every `.chat()` call creates a LangFuse trace with nested spans:

```mermaid
flowchart TD
    T[trace: agent_chat] --> N1[node_recall<br/>ST + LT retrieval]
    T --> N2[node_supervisor<br/>router LLM generation]
    T --> N3["node_[agent]<br/>tool call + synthesis"]
    T --> N4[node_save_memory<br/>ST store + LT distillation]
```

Dashboard: [LangFuse Cloud](https://cloud.langfuse.com) > Traces > filter by tag `agent`

---

## Dependencies

Key packages (see `requirements.txt` for full list):

```
langgraph>=0.0.40              # Graph-based agent orchestration
langchain>=0.1.0               # LLM framework
langchain-openai               # OpenAI/OpenRouter integration
fastapi>=0.104.0               # Async API server
uvicorn>=0.24.0                # ASGI server
supabase>=2.0.0                # PostgreSQL (CRM + memory)
qdrant-client>=1.7.0           # Vector store (RAG + CAG cache)
tavily-python>=0.3.0           # Web search
langfuse>=2.0.0                # Observability
tiktoken                       # Token counting
python-dotenv                  # Environment management
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **"No module named langgraph"** | Run `pip install -r requirements.txt` from `Week 10/` |
| **Supabase connection refused** | Verify `SUPABASE_URL` and `SUPABASE_KEY` in `.env`; check project is active |
| **Schema mismatch / missing tables** | Run `python scripts/init_supabase.py` to create tables before seeding |
| **Qdrant timeout** | Check `QDRANT_URL` and `QDRANT_API_KEY`; free-tier clusters may sleep after inactivity |
| **FastAPI won't start** | Check port 8000 is free; try `lsof -i :8000` to find conflicts |
| **SSE stream hangs** | Use `curl -N` (no buffering); some HTTP clients buffer SSE by default |
| **LangFuse not connecting** | LangFuse is optional — leave keys blank to skip tracing |
| **Graph visualization not rendering** | Install `pygraphviz` or use the `/graph` API endpoint for Mermaid output |
| **Import errors in Jupyter** | Launch Jupyter from `Week 10/` root or add `sys.path` as in notebook setup cells |
| **Memory store empty** | Run all seed scripts in order: `init_supabase.py` → `seed_crm_unified.py` → `ingest_to_qdrant.py` → `seed_procedures.py` |
