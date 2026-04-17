"""
main.py
─────────────────────────────────────────────────────────────────────────────
FastAPI backend for the Dark Matter Research Multi-Agent System.

Endpoints:
  GET  /               → Serve frontend HTML
  POST /api/analyze    → Start pipeline, stream progress via SSE
  GET  /api/report/:id → Retrieve saved report
  GET  /api/health     → Health check

SSE Event Types:
  start         → Pipeline initialized
  node_complete → An agent node completed (includes state snapshot)
  complete      → Pipeline finished with final report
  error         → Pipeline error
"""

import asyncio
import json
import logging
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from core.config import settings
from core.graph import build_graph
from core.state import ResearchState

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("agent.api")

# ─── Output directory ─────────────────────────────────────────────────────────
Path(settings.reports_dir).mkdir(parents=True, exist_ok=True)

# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="⚛️ Dark Matter Research Agent",
    description="AI Multi-Agent System — LangGraph + Google Gemini",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend static files
app.mount("/static", StaticFiles(directory="frontend"), name="static")


# ─── Models ───────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    query: str = Field(
        default="dark matter WIMP direct detection experiments 2024",
        min_length=3,
        max_length=200,
        description="arXiv search query",
    )
    max_papers: int = Field(default=3, ge=1, le=7, description="Papers to analyze")
    topic: str = Field(default="Dark Matter Research", description="Topic label")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main frontend application."""
    index = Path("frontend/index.html")
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend not found. Run from project root.")
    return FileResponse(str(index))


@app.post("/api/analyze")
async def analyze_stream(request: AnalyzeRequest):
    """
    Run the multi-agent pipeline and stream progress via Server-Sent Events.

    Each SSE 'data' is a JSON object. Listen for event types:
      'start'         → pipeline kicked off
      'node_complete' → one agent node has finished
      'complete'      → pipeline done; contains final_report
      'error'         → something went wrong
    """
    report_id = str(uuid.uuid4())[:8].upper()
    logger.info(
        f"📬 New request [ID:{report_id}] query='{request.query}' max_papers={request.max_papers}"
    )

    async def generate():
        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue()

        # ── Initial state ──────────────────────────────────────────────────────
        initial_state: ResearchState = {
            "query":          request.query,
            "max_papers":     request.max_papers,
            "topic":          request.topic,
            "papers":         [],
            "analyses":       [],
            "draft_report":   "",
            "critic_feedback":"",
            "final_report":   "",
            "quality_score":  0,
            "iteration":      0,
            "status":         "starting",
            "error":          None,
            "messages":       [],
        }

        # Accumulate full state across stream events
        accumulated: dict = dict(initial_state)

        # ── Run graph in background thread ─────────────────────────────────────
        def run_graph():
            try:
                graph = build_graph()
                for event in graph.stream(initial_state):
                    loop.call_soon_threadsafe(queue.put_nowait, ("event", event))
            except Exception as exc:
                logger.error(f"❌ Graph error: {exc}", exc_info=True)
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        thread = threading.Thread(target=run_graph, daemon=True, name=f"graph-{report_id}")
        thread.start()

        # ── Send start event ───────────────────────────────────────────────────
        yield {
            "data": json.dumps({
                "type":       "start",
                "report_id":  report_id,
                "query":      request.query,
                "max_papers": request.max_papers,
                "message":    f"🚀 Pipeline started for: '{request.query}'",
            })
        }

        # ── Node label map ─────────────────────────────────────────────────────
        node_labels = {
            "fetcher":  "🔍 Searching arXiv for papers...",
            "analyzer": "🔬 Analyzing papers with Gemini...",
            "writer":   "✍️  Synthesizing research report...",
            "critic":   "🧐 Peer-reviewing the report...",
        }

        # ── Stream events ──────────────────────────────────────────────────────
        while True:
            try:
                msg_type, data = await asyncio.wait_for(queue.get(), timeout=180.0)
            except asyncio.TimeoutError:
                yield {"data": json.dumps({"type": "error", "message": "⏱️ Timeout (180 s)"})}
                break

            if msg_type == "done":
                break

            if msg_type == "error":
                yield {"data": json.dumps({"type": "error", "message": f"❌ {data}"})}
                break

            # ── Process node event ─────────────────────────────────────────────
            node_name = list(data.keys())[0]
            updates = data[node_name]
            for key, val in updates.items():
                if val is not None:
                    accumulated[key] = val

            papers   = accumulated.get("papers", [])
            analyses = accumulated.get("analyses", [])

            payload = {
                "type":            "node_complete",
                "node":            node_name,
                "node_label":      node_labels.get(node_name, node_name),
                "status":          accumulated.get("status", ""),
                "papers_count":    len(papers),
                "analyses_count":  len(analyses),
                "quality_score":   accumulated.get("quality_score", 0),
                "iteration":       accumulated.get("iteration", 0),
                "report_id":       report_id,
                "error":           accumulated.get("error"),
                "papers": [
                    {
                        "title":     p["title"],
                        "arxiv_id":  p["arxiv_id"],
                        "authors":   p["authors"][:2],
                        "published": p["published"],
                    }
                    for p in papers[:8]
                ],
            }

            # Include report payload only from critic node
            if node_name == "critic":
                payload["final_report"]    = accumulated.get("final_report", "")
                payload["critic_feedback"] = accumulated.get("critic_feedback", "")

            yield {"data": json.dumps(payload)}
            await asyncio.sleep(0.05)

        # ── Final event ────────────────────────────────────────────────────────
        final_report  = accumulated.get("final_report") or accumulated.get("draft_report", "")
        quality_score = accumulated.get("quality_score", 0)

        # Save report to disk
        if final_report:
            report_path = Path(settings.reports_dir) / f"{report_id}.md"
            report_path.write_text(final_report, encoding="utf-8")
            logger.info(f"💾 Report saved → {report_path}")

        yield {
            "data": json.dumps({
                "type":          "complete",
                "report_id":     report_id,
                "final_report":  final_report,
                "quality_score": quality_score,
                "papers_count":  len(accumulated.get("papers", [])),
                "message":       f"✅ Done! Quality score: {quality_score}/100",
            })
        }

        thread.join(timeout=5)
        logger.info(f"✅ Pipeline complete [ID:{report_id}] score={quality_score}/100")

    return EventSourceResponse(generate())


@app.get("/api/report/{report_id}")
async def get_report(report_id: str):
    """Retrieve a saved report by its ID."""
    path = Path(settings.reports_dir) / f"{report_id}.md"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{report_id}' not found")
    content = path.read_text(encoding="utf-8")
    return {"report_id": report_id, "content": content, "size": len(content)}


@app.get("/api/health")
async def health():
    """Health check."""
    return {
        "status":  "healthy",
        "service": "Dark Matter Research Agent",
        "model":   settings.llm_model,
        "version": "1.0.0",
    }
