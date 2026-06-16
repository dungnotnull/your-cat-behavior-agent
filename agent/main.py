
"""
Cat Behavior Agent ??? entry point.
CLI via Click + REST API via FastAPI.
"""
from __future__ import annotations

import json
import logging
import os
import sys

import click
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from typing import List, Optional

from agent.utils.logging_config import configure_logging

configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("cat-behavior-agent")

# ?????? Pydantic schemas ???????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

class AnalyzeFileRequest(BaseModel):
    audio_path: str
    cat_id: Optional[str] = None
    image_path: Optional[str] = None


class AnalysisResponse(BaseModel):
    session_id: str
    is_valid: bool
    behavior_label: str = ""
    confidence: float = 0.0
    urgency_level: str = "low"
    narrative: str = ""
    guidance_steps: List[str] = []
    llm_provider: str = "fallback"
    error: str = ""


class CatProfileRequest(BaseModel):
    cat_id: str
    name: str = ""
    breed: str = ""
    age_years: float = 0.0
    sex: str = ""
    is_neutered: bool = False
    notes: str = ""


class MicrophoneRequest(BaseModel):
    duration: float = 3.0
    cat_id: Optional[str] = None


# ?????? FastAPI app ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

_orchestrator = None


def get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        from agent.orchestrator import CatBehaviorOrchestrator
        config = {}
        if os.path.exists("config/agent_config.yaml"):
            try:
                import yaml
                with open("config/agent_config.yaml") as f:
                    cfg = yaml.safe_load(f)
                config = cfg.get("agent", {})
            except Exception:
                logger.warning("Could not load config/agent_config.yaml")
        _orchestrator = CatBehaviorOrchestrator(config)
    return _orchestrator


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    global _orchestrator
    if _orchestrator is not None:
        try:
            _orchestrator.close()
        except Exception as e:
            logger.debug("Orchestrator shutdown error: %s", e)


app = FastAPI(
    title="Cat Behavior Agent",
    description="Real-time feline vocalization analysis via ML/DL and LLM reasoning",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"agent": "cat-behavior-agent", "version": "1.0.0", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "agent": "cat-behavior-agent", "version": "1.0.0"}


@app.post("/api/v1/analyze/file", response_model=AnalysisResponse)
def analyze_file(req: AnalyzeFileRequest):
    orch = get_orchestrator()
    result = orch.analyze_file(req.audio_path, req.cat_id, req.image_path)
    return AnalysisResponse(**{k: result.get(k, AnalysisResponse.__fields__[k].default) for k in AnalysisResponse.__fields__})


@app.post("/api/v1/analyze/upload", response_model=AnalysisResponse)
async def analyze_upload(file: UploadFile = File(...), cat_id: Optional[str] = None):
    import tempfile
    suffix = os.path.splitext(file.filename or ".wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    try:
        orch = get_orchestrator()
        result = orch.analyze_file(tmp_path, cat_id)
    finally:
        os.unlink(tmp_path)
    return AnalysisResponse(**{k: result.get(k, AnalysisResponse.__fields__[k].default) for k in AnalysisResponse.__fields__})


@app.post("/api/v1/analyze/microphone", response_model=AnalysisResponse)
def analyze_microphone(req: MicrophoneRequest):
    orch = get_orchestrator()
    result = orch.analyze_microphone(req.duration, req.cat_id)
    return AnalysisResponse(**{k: result.get(k, AnalysisResponse.__fields__[k].default) for k in AnalysisResponse.__fields__})


@app.post("/api/v1/cats/profile")
def create_profile(req: CatProfileRequest):
    orch = get_orchestrator()
    orch._get_memory().upsert_cat_profile(
        req.cat_id, req.name, req.breed, req.age_years, req.sex, req.is_neutered, req.notes
    )
    return {"status": "ok", "cat_id": req.cat_id}


@app.get("/api/v1/cats/{cat_id}/profile")
def get_profile(cat_id: str):
    orch = get_orchestrator()
    profile = orch._get_memory().get_cat_profile(cat_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Cat profile not found")
    return profile


@app.get("/api/v1/cats/{cat_id}/sessions")
def get_sessions(cat_id: str, limit: int = 20):
    orch = get_orchestrator()
    return orch._get_memory().get_recent_sessions(cat_id, limit)


@app.post("/api/v1/knowledge/update")
def update_knowledge():
    orch = get_orchestrator()
    return orch.update_knowledge()


@app.get("/api/v1/shared/knowledge")
def shared_knowledge():
    """Return papers relevant to sibling agents such as dog-behavior-agent."""
    try:
        from tools.cross_agent_bridge import CrossAgentBridge
        bridge = CrossAgentBridge()
        return bridge.to_json()
    except Exception as e:
        logger.warning("Shared knowledge endpoint failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/shared/knowledge/export")
def export_shared_knowledge():
    """Trigger export of shared knowledge to the cross-agent file."""
    orch = get_orchestrator()
    return orch.export_shared_knowledge()


@app.get("/api/v1/cost")
def cost_report():
    return get_orchestrator().get_cost_report()


@app.get("/api/v1/stats")
def stats():
    return get_orchestrator().get_stats()


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    metrics = get_orchestrator().get_prometheus_metrics()
    return PlainTextResponse(
        content=metrics,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ?????? Click CLI ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

@click.group()
def cli():
    """Cat Behavior Agent ??? decode your cat's vocalizations with AI."""


@cli.command()
@click.argument("audio_path")
@click.option("--cat-id", default=None, help="Cat profile ID")
@click.option("--image-path", default=None, help="Optional image for visual analysis")
def analyze(audio_path, cat_id, image_path):
    """Analyze a cat audio file."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        result = orch.analyze_file(audio_path, cat_id, image_path)
        if not result.get("is_valid"):
            click.echo(f"Error: {result.get('error', 'unknown error')}", err=True)
            sys.exit(1)
        click.echo(f"\nBehavior: {result['behavior_label']} ({result['confidence']:.0%})")
        click.echo(f"Urgency:  {result['urgency_level']}")
        click.echo(f"\n{result['narrative']}\n")
        for i, step in enumerate(result.get("guidance_steps", []), 1):
            click.echo(f"  {i}. {step}")
        click.echo(f"\n[LLM: {result['llm_provider']}]")
    finally:
        orch.close()


@cli.command()
@click.option("--duration", default=3.0, help="Recording duration in seconds")
@click.option("--cat-id", default=None, help="Cat profile ID")
def listen(duration, cat_id):
    """Record microphone and analyze cat sounds."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        click.echo(f"Recording for {duration}s...")
        result = orch.analyze_microphone(duration, cat_id)
        if not result.get("is_valid"):
            click.echo(f"Error: {result.get('error', 'unknown')}", err=True)
            sys.exit(1)
        click.echo(f"\nBehavior: {result['behavior_label']} ({result['confidence']:.0%})")
        click.echo(f"Urgency:  {result['urgency_level']}")
        click.echo(f"\n{result['narrative']}")
    finally:
        orch.close()


@cli.command()
@click.argument("cat_id")
@click.option("--name", default="", help="Cat name")
@click.option("--breed", default="", help="Cat breed")
@click.option("--age", default=0.0, help="Cat age in years")
@click.option("--sex", default="", help="Cat sex (male/female)")
@click.option("--neutered/--intact", default=False, help="Is neutered/spayed")
def profile(cat_id, name, breed, age, sex, neutered):
    """Create or update a cat profile."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        orch._get_memory().upsert_cat_profile(cat_id, name, breed, age, sex, neutered)
        click.echo(f"Profile saved for cat: {cat_id}")
    finally:
        orch.close()


@cli.command()
@click.argument("cat_id")
@click.option("--limit", default=20, help="Number of sessions to show")
def history(cat_id, limit):
    """Show analysis history for a cat."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        sessions = orch._get_memory().get_recent_sessions(cat_id, limit)
        click.echo(f"\n{'Date':<22} {'Behavior':<25} {'Confidence':<12} {'Urgency'}")
        click.echo("-" * 70)
        for s in sessions:
            click.echo(
                f"{s['created_at'][:19]:<22} {s['behavior_label']:<25} {s['confidence']:<12.0%} {s['urgency_level']}"
            )
    finally:
        orch.close()


@cli.command()
def update_knowledge():
    """Trigger a manual knowledge base update."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        click.echo("Updating knowledge base...")
        result = orch.update_knowledge()
        click.echo(json.dumps(result, indent=2))
    finally:
        orch.close()


@cli.command()
def cost_report():
    """Show LLM cost report."""
    from agent.orchestrator import CatBehaviorOrchestrator
    orch = CatBehaviorOrchestrator()
    try:
        report = orch.get_cost_report()
        click.echo(json.dumps(report, indent=2))
    finally:
        orch.close()


@cli.command()
@click.option("--host", default="0.0.0.0", help="Server host")
@click.option("--port", default=8010, help="Server port")
@click.option("--start-scheduler", is_flag=True, default=False, help="Start background scheduler")
def serve(host, port, start_scheduler):
    """Start the REST API server."""
    if start_scheduler:
        orch = get_orchestrator()
        orch.start_scheduler()
    uvicorn.run("agent.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
