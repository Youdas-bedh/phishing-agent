"""Serve the local phishing analysis API and web interface."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from src.agents import OllamaPhishingAgent, PhishingAnalysisAgent
from src.integrations import MailboxCollector, MailboxConfig, MailboxStore
from src.integrations.mailbox import MailboxError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "src" / "web" / "static"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_tfidf_logreg.joblib"
load_dotenv(PROJECT_ROOT / ".env")


class EmailAnalysisRequest(BaseModel):
    sender: str = Field(default="", max_length=500)
    recipient: str = Field(default="", max_length=500)
    subject: str = Field(default="", max_length=1_000)
    body: str = Field(min_length=1, max_length=100_000)

    @field_validator("body")
    @classmethod
    def body_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le corps de l'email ne peut pas être vide.")
        return value


class SignalResponse(BaseModel):
    code: str
    title: str
    description: str
    severity: Literal["low", "medium", "high"]
    matches: list[str]


class EvidenceResponse(BaseModel):
    term: str
    direction: Literal["risk", "legitimate"]
    contribution: float


class ModelResponse(BaseModel):
    name: str
    created_at_utc: str | None


class AgentResponse(BaseModel):
    status: Literal["completed", "fallback"]
    model: str
    summary: str
    reasoning: list[str]
    recommended_action: str
    confidence: Literal["low", "medium", "high"]
    semantic_verdict: Literal["phishing", "suspicious", "legitimate"] | None = None
    semantic_reason: str | None = None
    tools_used: list[str]
    latency_ms: float
    detail: str | None = None


class AnalysisResponse(BaseModel):
    analysis_id: str
    verdict: Literal["phishing", "suspicious", "legitimate"]
    baseline_verdict: Literal["phishing", "suspicious", "legitimate"]
    decision_source: Literal["ollama_agent", "baseline_policy", "baseline_fallback"]
    risk_level: Literal["low", "elevated", "high", "critical"]
    phishing_probability: float
    decision_threshold: float
    phishing_threshold: float
    score_is_calibrated: bool
    authentication: dict[Literal["spf", "dkim", "dmarc"], str]
    signals: list[SignalResponse]
    evidence: list[EvidenceResponse]
    recommendations: list[str]
    model: ModelResponse
    agent: AgentResponse
    latency_ms: float


def resolve_model_path() -> Path:
    configured_path = os.getenv("PHISHING_MODEL_PATH")
    return Path(configured_path).expanduser().resolve() if configured_path else DEFAULT_MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    detector = PhishingAnalysisAgent(
        resolve_model_path(),
        review_threshold=float(os.getenv("PHISHING_REVIEW_THRESHOLD", "0.50")),
        phishing_threshold=float(os.getenv("PHISHING_HIGH_THRESHOLD", "0.90")),
        trusted_auth_servers=tuple(
            server.strip()
            for server in os.getenv("TRUSTED_AUTH_SERVERS", "mx.google.com").split(",")
            if server.strip()
        ),
    )
    agent = OllamaPhishingAgent(
        detector,
        model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    )
    mailbox_config = MailboxConfig.from_env(PROJECT_ROOT)
    mailbox = MailboxCollector(mailbox_config, MailboxStore(mailbox_config.database_path))
    app.state.agent = agent
    app.state.mailbox = mailbox
    mailbox.start(agent)
    try:
        yield
    finally:
        mailbox.stop()


app = FastAPI(
    title="Phishing Agent API",
    description="API locale de détection et d'explication des emails de phishing.",
    version="0.2.0",
    docs_url="/api/docs",
    redoc_url=None,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def web_interface() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request) -> dict[str, object]:
    agent: OllamaPhishingAgent = request.app.state.agent
    mailbox: MailboxCollector = request.app.state.mailbox
    return {
        "status": "ready",
        "backend": "local-gpu-agent",
        "model": agent.metadata.get("model_type", "cuML phishing baseline"),
        "review_threshold": agent.threshold,
        "phishing_threshold": agent.phishing_threshold,
        "ollama": agent.health(),
        "mailbox": mailbox.status(),
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze_email(payload: EmailAnalysisRequest, request: Request) -> dict[str, object]:
    agent: OllamaPhishingAgent = request.app.state.agent
    try:
        return agent.analyze(
            sender=payload.sender,
            recipient=payload.recipient,
            subject=payload.subject,
            body=payload.body,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=f"Inference GPU indisponible: {error}") from error


@app.get("/api/mailbox/status")
def mailbox_status(request: Request) -> dict[str, object]:
    mailbox: MailboxCollector = request.app.state.mailbox
    return mailbox.status()


@app.post("/api/mailbox/sync")
def synchronize_mailbox(request: Request) -> dict[str, object]:
    mailbox: MailboxCollector = request.app.state.mailbox
    try:
        return mailbox.sync_once()
    except MailboxError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.get("/api/mailbox/messages")
def mailbox_messages(request: Request, limit: int = 50) -> list[dict[str, object]]:
    mailbox: MailboxCollector = request.app.state.mailbox
    return mailbox.store.list_recent(limit)


@app.get("/api/mailbox/messages/{analysis_id}", response_model=AnalysisResponse)
def mailbox_message(analysis_id: str, request: Request) -> dict[str, object]:
    mailbox: MailboxCollector = request.app.state.mailbox
    analysis = mailbox.store.get_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    return analysis
