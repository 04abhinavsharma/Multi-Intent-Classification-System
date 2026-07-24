"""HTTP bridge exposing the Intent Router pipeline to the Next.js frontend.

Wraps the existing ``IntentClassifier`` and ``Planner`` behind a small JSON API
under ``/api/*`` (the path the frontend proxy in ``next.config.mjs`` targets).

Run (from ``python-backend/``):

    uvicorn server:app --host 127.0.0.1 --port 8000 --reload
    # or simply
    python server.py

The Planner uses a ``ScriptedLLM`` mock by default so the API always runs even
without credentials (multi-intent prompts then return a canned demonstration
plan). When the planner team wires up a Leo agent, swap the default below to
``LeoAgentClient(agent_id="<PLANNER_AGENT_ID>")``.
"""

from __future__ import annotations

import os
import sys
import tempfile
import json
import logging
import base64
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency in some environments
    load_dotenv = None  # type: ignore[assignment]

# Make the ``src/`` layout importable without an editable install.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Load backend env explicitly before importing modules that read env at import time.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if load_dotenv is not None:
    if _ENV_PATH.exists():
        if _ENV_PATH.stat().st_size == 0:
            print(
                f"[env] WARNING: {_ENV_PATH} is empty; optional runtime settings are unset.",
                file=sys.stderr,
            )
        load_dotenv(dotenv_path=_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from techathon.doc_qa import DocQAAgent, DocQAStore
from techathon.dispatcher import Dispatcher
from techathon.graph.langgraph_scripts import (
    LangGraphMergerClient,
    LangGraphPlannerClient,
    get_active_llm_model,
)
from techathon.intent import IntentClassifier, LLMIntentClassifier, LLMSegmenter
from techathon.merger import Merger
from techathon.planner import Planner, execution_waves
from techathon.schemas import ClassificationResult, DispatchResult, Plan

app = FastAPI(title="Intent Router API", version="0.1.0")

# Permissive CORS so the API can also be hit directly during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Heavy singletons (the embedding model load is expensive); built lazily.
_classifier: IntentClassifier | None = None
_planner: Planner | None = None
_dispatcher: Dispatcher | None = None
_merger: Merger | None = None

_RUNTIME_AGENTS: list[str] = [
    "segmenter",
    "classifier",
    "judge",
    "planner",
    "data_query",
    "doc_qa",
    "web_retrieval",
    "code",
    "compute_reason",
    "content_gen",
    "general",
    "merger",
]


class _RoutingCaptureHandler(logging.Handler):
    """In-memory JSON collector for techathon routing logs."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        try:
            parsed = json.loads(msg)
        except Exception:
            return
        if isinstance(parsed, dict):
            self.events.append(parsed)


def _capture_routing_logs() -> tuple[logging.Logger, _RoutingCaptureHandler]:
    from techathon.instrumentation import get_routing_logger

    logger = get_routing_logger()
    handler = _RoutingCaptureHandler()
    logger.addHandler(handler)
    return logger, handler


def _release_routing_logs(logger: logging.Logger, handler: _RoutingCaptureHandler) -> list[dict]:
    logger.removeHandler(handler)
    handler.close()
    return handler.events


def _agent_link_payload() -> dict[str, dict[str, str | None]]:
    payload: dict[str, dict[str, str | None]] = {}
    model = get_active_llm_model()
    for agent in _RUNTIME_AGENTS:
        payload[agent] = {
            "runtime": "langgraph_local",
            "llm_model": model,
            "invoke_url": None,
            "curl": None,
        }
    return payload


def get_classifier() -> IntentClassifier:
    global _classifier
    if _classifier is None:
        judge = None
        judge_agent_id = (os.getenv("LEO_JUDGE_AGENT_ID") or "").strip()
        if judge_agent_id and "<" not in judge_agent_id and ">" not in judge_agent_id:
            from techathon.intent.judge import LowConfidenceJudge

            judge = LowConfidenceJudge()
        _classifier = IntentClassifier(
            log_decisions=True,
            judge=judge,
            segmenter_llm=LLMSegmenter(),
            classifier_llm=LLMIntentClassifier(),
        )
    return _classifier


def get_planner() -> Planner:
    global _planner
    if _planner is None:
        _planner = Planner(LangGraphPlannerClient(), log_decisions=True)
    return _planner


def get_dispatcher() -> Dispatcher:
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = Dispatcher(log_decisions=False)
    return _dispatcher


def get_merger() -> Merger:
    global _merger
    if _merger is None:
        _merger = Merger(LangGraphMergerClient(), log_decisions=False)
    return _merger


def _build_dispatcher_for_document(doc_agent: DocQAAgent) -> Dispatcher:
    """Build a per-request dispatcher that routes doc_qa tasks to DocPlus.

    Other agent domains keep the same local LangGraph runtime behavior as the
    default dispatcher.
    """
    return Dispatcher(clients={"doc_qa": doc_agent}, log_decisions=False)


async def _parse_execute_input(
    request: Request,
) -> tuple[str, bytes | None, str | None, ClassificationResult | None, str | None]:
    """Accept JSON and multipart payloads for /api/execute.

    Returns ``(prompt, file_bytes, file_name, prior_classification, clarification_answer)``.

    JSON shape (preferred for BFF PDF proxy):
      {"prompt": "...", "file_name": "doc.pdf", "file_content_base64": "..."}

    multipart/form-data shape (direct curl / browser):
      prompt=<text>, file=<pdf>
    """
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        prompt = str(form.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        file_bytes: bytes | None = None
        file_name: str | None = None
        file_obj = form.get("file")
        if file_obj is not None:
            if isinstance(file_obj, UploadFile):
                file_name = (file_obj.filename or "document.pdf").strip()
                file_bytes = await file_obj.read()
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"file must be a valid upload (received {type(file_obj).__name__})",
                )
        raw_answer = form.get("clarification_answer")
        clarification_answer = str(raw_answer).strip() if raw_answer is not None else None
        raw_classification = form.get("classification")
        prior_classification: ClassificationResult | None = None
        if raw_classification is not None:
            try:
                parsed = json.loads(str(raw_classification))
                prior_classification = ClassificationResult.model_validate(parsed)
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail="classification must be valid JSON in multipart requests",
                ) from exc
        return prompt, file_bytes, file_name, prior_classification, clarification_answer

    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="invalid request body") from exc

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")
    prior_classification: ClassificationResult | None = None
    if body.get("classification") is not None:
        prior_classification = ClassificationResult.model_validate(body["classification"])
    raw_answer = body.get("clarification_answer")
    clarification_answer = (
        str(raw_answer).strip() if raw_answer is not None and str(raw_answer).strip() else None
    )
    file_bytes = None
    file_name = None
    raw_b64 = body.get("file_content_base64")
    if raw_b64 is not None and str(raw_b64).strip():
        try:
            file_bytes = base64.b64decode(str(raw_b64))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="file_content_base64 is not valid base64") from exc
        file_name = str(body.get("file_name") or "document.pdf").strip()
    return prompt, file_bytes, file_name, prior_classification, clarification_answer


class PromptIn(BaseModel):
    prompt: str


class ClassificationIn(BaseModel):
    classification: dict


class RefineIn(BaseModel):
    classification: dict
    answer: str


class DispatchIn(BaseModel):
    plan: dict


class DispatchWaveIn(BaseModel):
    plan: dict
    wave_index: int
    task_outputs: dict[str, str] = {}


class MergeIn(BaseModel):
    task_outputs: dict
    prompt: str
    trace_id: str | None = None
    plan: dict | None = None


@app.get("/api/health")
def health() -> dict:
    clf = get_classifier()
    model = get_active_llm_model()
    return {
        "status": "ok",
        "classifier": "langgraph_hybrid" if clf._llm_pipeline_available() else "embedding_fallback",
        "judge": "configured" if clf.judge is not None else "disabled",
        "planner": "langgraph_local",
        "dispatcher": "langgraph_local",
        "merger": "langgraph_local",
        "llm_model": model,
        "routes": {
            "dispatch_wave": True,
            "plan": True,
        },
        "agent_keys": list(_RUNTIME_AGENTS),
        "agent_links": _agent_link_payload(),
    }


@app.post("/api/classify")
async def classify(body: PromptIn) -> dict:
    clf = get_classifier()
    if clf._llm_pipeline_available():
        result = await clf.classify_async(body.prompt)
    else:
        result = clf.classify(body.prompt)
    return result.model_dump(mode="json")


@app.post("/api/refine")
async def refine(body: RefineIn) -> dict:
    prior = ClassificationResult.model_validate(body.classification)
    clf = get_classifier()
    if clf._llm_pipeline_available():
        result = await clf.refine_async(prior, body.answer)
    else:
        result = clf.refine(prior, body.answer)
    return result.model_dump(mode="json")


@app.post("/api/plan")
async def plan(body: ClassificationIn) -> dict:
    classification = ClassificationResult.model_validate(body.classification)
    result_plan = await get_planner().plan(classification)
    return {
        "plan": result_plan.model_dump(mode="json"),
        "waves": execution_waves(result_plan),
    }


@app.post("/api/pipeline")
async def pipeline(body: PromptIn) -> dict:
    """Classify, then (unless clarification is needed) plan — in one call."""
    clf = get_classifier()
    if clf._llm_pipeline_available():
        result = await clf.classify_async(body.prompt)
    else:
        result = clf.classify(body.prompt)
    payload: dict = {"classification": result.model_dump(mode="json")}

    if result.needs_clarification:
        payload["plan"] = None
        payload["waves"] = []
        return payload

    built_plan = await get_planner().plan(result)
    payload["plan"] = built_plan.model_dump(mode="json")
    payload["waves"] = execution_waves(built_plan)
    return payload


@app.post("/api/dispatch")
async def dispatch(body: DispatchIn) -> dict:
    """Execute a plan wave-by-wave, returning each node's agent output."""
    plan_obj = Plan.model_validate(body.plan)
    result = await get_dispatcher().dispatch(plan_obj)
    return result.model_dump(mode="json")


@app.post("/api/dispatch-wave")
async def dispatch_wave(body: DispatchWaveIn) -> dict:
    """Execute one dispatch wave so the frontend can stream progress live."""
    from techathon.dispatcher.dispatcher import DispatcherError

    plan_obj = Plan.model_validate(body.plan)
    try:
        task_outputs, done = await get_dispatcher().dispatch_wave(
            plan_obj, body.wave_index, body.task_outputs
        )
    except DispatcherError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "task_outputs": task_outputs,
        "wave_index": body.wave_index,
        "done": done,
        "trace_id": plan_obj.trace_id,
    }


@app.post("/api/merge")
async def merge(body: MergeIn) -> dict:
    """Synthesise the dispatcher's per-node outputs into one final answer."""
    dispatch_result = DispatchResult(
        task_outputs=body.task_outputs,
        trace_id=body.trace_id,
    )
    plan_obj = Plan.model_validate(body.plan) if body.plan else None
    result = await get_merger().merge(dispatch_result, body.prompt, plan=plan_obj)
    return result.model_dump(mode="json")


@app.post("/api/execute")
async def execute(request: Request) -> dict:
    """Run the full pipeline (classify → plan → dispatch → merge) in one call.

    This is the endpoint the frontend uses to drive the live visualization.
    On a clarification gate it returns early with null plan/outputs/answer.
    """
    routing_logger, routing_handler = _capture_routing_logs()
    try:
        prompt, file_bytes, file_name, prior_classification, clarification_answer = await _parse_execute_input(request)
        prompt_for_classification = prompt
        dispatcher = get_dispatcher()
        temp_path: str | None = None

        # If a PDF is attached, ingest it for DocPlus/doc_qa and bias the prompt so
        # the planner routes document-focused work to doc_qa.
        if file_bytes is not None:
            filename = (file_name or "document.pdf").strip()
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="only .pdf files are supported")
            if not file_bytes:
                raise HTTPException(status_code=400, detail="uploaded file is empty")
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(file_bytes)
                temp_path = tmp.name
            try:
                store = DocQAStore()
                chunks = store.ingest(temp_path)
                if chunks == 0:
                    raise HTTPException(status_code=400, detail="uploaded PDF produced no readable text")
                doc_agent = DocQAAgent(store)
                dispatcher = _build_dispatcher_for_document(doc_agent)
                prompt_for_classification = (
                    f"{prompt.strip()}\n\n"
                    "Use the uploaded PDF document as a primary source via the DOC_QA (DocPlus) agent."
                )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"failed to ingest uploaded PDF: {exc}") from exc
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        clf = get_classifier()
        if prior_classification is not None and clarification_answer:
            if clf._llm_pipeline_available():
                classification = await clf.refine_async(
                    prior_classification, clarification_answer
                )
            else:
                classification = clf.refine(prior_classification, clarification_answer)
        else:
            if clf._llm_pipeline_available():
                classification = await clf.classify_async(prompt_for_classification)
            else:
                classification = clf.classify(prompt_for_classification)
        payload: dict = {
            "classification": classification.model_dump(mode="json"),
            "plan": None,
            "waves": [],
            "task_outputs": None,
            "final_answer": None,
        }

        if classification.needs_clarification:
            return payload

        built_plan = await get_planner().plan(classification)
        payload["plan"] = built_plan.model_dump(mode="json")
        payload["waves"] = execution_waves(built_plan)

        dispatch_result = await dispatcher.dispatch(built_plan)
        payload["task_outputs"] = dispatch_result.task_outputs

        merge_result = await get_merger().merge(
            dispatch_result, classification.refined_prompt, plan=built_plan
        )
        payload["final_answer"] = merge_result.final_answer
        return payload
    finally:
        logs = _release_routing_logs(routing_logger, routing_handler)
        # Attach debug payload for frontend "flow debugger" rendering.
        # When execute() returned early (clarification), FastAPI still serialises
        # this mutation because dicts are mutable references in-scope.
        try:
            payload["debug"] = {
                "routing_logs": logs,
                "agent_links": _agent_link_payload(),
            }
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
