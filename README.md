<div align="center">

<h1>⚛️ SciAgent</h1>
<h3>Multi-Agent Research Assistant</h3>

<p><i>An autonomous AI pipeline that fetches, analyzes, writes, and peer-reviews scientific papers — so you don't have to.</i></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-0.2+-FF4F00?style=flat-square&logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/Gemini_2.5_Flash-4285F4?style=flat-square&logo=google&logoColor=white" />
  <img src="https://img.shields.io/badge/arXiv_API-b31b1b?style=flat-square&logo=arxiv&logoColor=white" />
  <img src="https://img.shields.io/badge/SSE_Streaming-live-brightgreen?style=flat-square" />
</p>

</div>

---

## 📌 Overview

**SciAgent** is an end-to-end autonomous AI system designed to accelerate scientific literature reviews. Built on a **Multi-Agent architecture** using **LangGraph**, it orchestrates a team of four specialized AI agents that collaborate — each with a distinct role — to produce a rigorous, structured academic research report.

The system is currently configured for **Physics & Dark Matter research** using the `arXiv` database, but its architecture is fully adaptable to any scientific domain, from biology to economics.

### 💡 Why SciAgent?

Traditional literature reviews require hours of reading dense PDFs, cross-referencing papers, and writing structured summaries — work that SciAgent reduces to a single query and a few minutes of processing.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔍 **Autonomous Paper Search** | Queries the arXiv database with natural-language search terms to retrieve the most relevant recent papers |
| 🔬 **Deep LLM Analysis** | Uses Gemini 2.5 Flash to extract methodology, equations, key findings, and limitations from each paper |
| ✍️ **Structured Report Synthesis** | Aggregates all analyses into a coherent, well-formatted Markdown academic report |
| 🧐 **Automated Peer Review Loop** | A dedicated Critic Agent scores the draft (0–100). If quality < 80, it triggers an automatic revision cycle |
| ⚡ **Real-Time Streaming UI** | A professional academic dashboard streams live agent progress via Server-Sent Events (SSE) |
| 💾 **Auto-Save Reports** | Every completed report is saved to `outputs/reports/` as a `.md` file |

---

## 🏗️ System Architecture

SciAgent uses a **LangGraph `StateGraph`** where a shared `ResearchState` object flows between agents. A conditional edge drives the revision loop.

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                 SciAgent Pipeline                   │
│                                                     │
│  [Fetcher] ──► [Analyzer] ──► [Writer] ──► [Critic] │
│                                  ▲           │      │
│                                  └─ revise ──┘      │
│                                     if score < 80   │
└─────────────────────────────────────────────────────┘
    │
    ▼
 Final Academic Report (.md)
```

### Agent Roles

| Agent | Powered By | Input | Output |
|---|---|---|---|
| 🔍 **Fetcher** | arXiv API | Search query | Paper metadata list |
| 🔬 **Analyzer** | Gemini 2.5 Flash | Paper abstract + metadata | Structured JSON analysis per paper |
| ✍️ **Writer** | Gemini 2.5 Flash | All analyses + critic feedback | Draft Markdown research report |
| 🧐 **Critic** | Gemini 2.5 Flash | Draft report | Quality score (0–100) + feedback notes |

---

## 📁 Project Structure

```
sciagent-research-assistant/
│
├── agents/
│   ├── fetcher_agent.py      # arXiv search node
│   ├── analyzer_agent.py     # Gemini paper deep-analysis node
│   ├── writer_agent.py       # Report synthesis + revision node
│   └── critic_agent.py       # Peer review + quality scoring node
│
├── core/
│   ├── state.py              # LangGraph ResearchState (TypedDict)
│   ├── config.py             # pydantic-settings configuration
│   └── graph.py              # StateGraph builder + conditional routing
│
├── tools/
│   ├── arxiv_tool.py         # arXiv API search wrapper
│   └── pdf_parser.py         # Text extraction utilities
│
├── frontend/
│   ├── index.html            # SciAgent web dashboard
│   ├── style.css             # Academic professional theme
│   └── app.js                # SSE client + real-time agent monitor
│
├── outputs/
│   └── reports/              # Auto-saved generated reports (.md)
│
├── main.py                   # FastAPI server entry point
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- A Google Gemini API Key — [get it free here](https://aistudio.google.com/app/apikey)

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/sciagent-research-assistant.git
cd sciagent-research-assistant

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS / Linux

# Install all dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Open `.env` and fill in your credentials:

```ini
GEMINI_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-2.5-flash
MAX_PAPERS=3
MAX_ITERATIONS=2
```

### 3. Run the Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

Open your browser at: **[http://localhost:8080](http://localhost:8080)**

---

## 🧪 Example Research Queries

Try these queries directly in the SciAgent dashboard:

```
dark matter WIMP direct detection experiments 2024
dark matter axion detection cavity experiments
sterile neutrino dark matter X-ray telescope observations
dark matter gravitational lensing weak lensing cosmology
dark matter LHC missing transverse energy signatures
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Agent Orchestration** | LangGraph `StateGraph` + conditional edges |
| **LLM Backend** | Google Gemini 2.5 Flash via `langchain-google-genai` |
| **Paper Retrieval** | arXiv Python Client (`arxiv>=2.1.0`) |
| **API Server** | FastAPI + `sse-starlette` (async SSE streaming) |
| **Frontend** | Vanilla HTML/CSS/JS · Source Serif 4 · MathJax · Marked.js |
| **Config Management** | `pydantic-settings` + `.env` |

---

## 🧠 Core Implementation Concepts

<details>
<summary><b>LangGraph Conditional Revision Loop</b></summary>

```python
def should_revise(state: ResearchState) -> str:
    score     = state.get("quality_score", 0)
    iteration = state.get("iteration", 0)

    if score >= 80 or iteration >= settings.max_iterations:
        return "end"      # Report approved — finalize
    return "revise"       # Score too low — send back to writer
```
</details>

<details>
<summary><b>Shared TypedDict State (ResearchState)</b></summary>

```python
class ResearchState(TypedDict):
    query:            str
    max_papers:       int
    topic:            str
    papers:           List[PaperInfo]
    analyses:         List[PaperAnalysis]
    draft_report:     str
    critic_feedback:  str
    final_report:     str
    quality_score:    int
    iteration:        int
    status:           str
    error:            Optional[str]
    messages:         Annotated[List[BaseMessage], operator.add]
```
</details>

<details>
<summary><b>Real-Time SSE Streaming Architecture</b></summary>

```python
# Server: LangGraph runs in background thread, pushes events via asyncio.Queue
def run_graph():
    for event in graph.stream(initial_state):
        loop.call_soon_threadsafe(queue.put_nowait, ("event", event))

# Client: Reads the stream and updates the dashboard live
const reader = resp.body.getReader();
// Each SSE event → agent node card updated in real time
```
</details>

---

## 📊 Portfolio Value

This project demonstrates professional competency across multiple disciplines:

- ✅ **Multi-Agent Orchestration** — LangGraph `StateGraph`, conditional routing, shared state management
- ✅ **LLM Engineering** — Prompt design, structured output parsing, iterative quality control
- ✅ **Physics Domain Knowledge** — Dark matter research workflow, scientific literature comprehension
- ✅ **Backend Engineering** — FastAPI production design, async SSE streaming, error handling
- ✅ **Frontend Development** — Real-time UI, academic design system, MathJax rendering
- ✅ **Software Architecture** — Modular agent design, type safety (TypedDict), structured logging

---

## 👤 Author

**[M Feby Khoiru Sidqi]** — AI Engineer & Physics Researcher

[![GitHub](https://img.shields.io/badge/GitHub-@yourusername-181717?style=flat-square&logo=github)](https://github.com/yourusername)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-yourprofile-0077B5?style=flat-square&logo=linkedin)](https://linkedin.com/in/yourprofile)

---

<div align="center">
  <sub>Built as a portfolio project demonstrating the intersection of <b>AI Engineering</b> × <b>Physics Research</b>.</sub>
</div>
