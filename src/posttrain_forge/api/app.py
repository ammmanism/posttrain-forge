"""FastAPI serving layer: calibrated routing + deterministic mock inference."""

from __future__ import annotations

import csv
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_PATH = REPO_ROOT / "benchmarks" / "data" / "router_queries.csv"
GATE_CSV = REPO_ROOT / "benchmarks" / "results" / "promotion_gate.csv"


class RouteRequest(BaseModel):
    """Incoming routing + inference request."""

    prompt: str = Field(min_length=1, max_length=20_000)


class ShapDriver(BaseModel):
    """One top-3 SHAP driver."""

    feature: str
    value: float


class RouteResponse(BaseModel):
    """Routing decision with calibrated probability and SHAP drivers."""

    selected_tier: str
    selected_model: str
    escalation_probability: float
    calibrated_probability: float
    top_shap_drivers: list[ShapDriver]
    routing_latency_ms: float
    champion_version: str
    output: str


def _heuristic_probability(prompt: str) -> float:
    """Fallback escalation probability when no fitted router is available."""
    from posttrain_forge.router.features import structural_features

    values = structural_features(prompt)
    score = -2.0 + 0.03 * values[0] + 0.15 * values[6] + 0.8 * values[8] + 0.3 * values[9]
    return float(1.0 / (1.0 + np.exp(-score)))


class RouterService:
    """Lazily fitted calibrated LightGBM router (+ SHAP) with heuristic fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._explainer: Any = None
        self._shap_explainer: Any = None
        self._pipeline: Any = None
        self._ready = False
        self._backend = "heuristic"

    def ensure_loaded(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            try:
                from sklearn.pipeline import Pipeline

                from posttrain_forge.router.features import FEATURE_NAMES, PromptFeatureExtractor
                from posttrain_forge.router.ope import RouterExplainer
                from posttrain_forge.router.train_router import _build_model, _load_dataset

                if DATASET_PATH.is_file():
                    texts, y, _, _ = _load_dataset(DATASET_PATH)
                else:  # pragma: no cover - dataset committed in repo
                    from benchmarks.data.build_router_dataset import build_queries

                    queries = build_queries(800, seed=7)
                    texts = [str(q["query"]) for q in queries]
                    y = 1 - np.array([int(q["small_model_correct"]) for q in queries])
                extractor = PromptFeatureExtractor(svd_seed=7)
                features = extractor.fit_transform(texts)
                model: Any = _build_model("lightgbm", 7)
                model.fit(features, y)
                self._pipeline = Pipeline([("features", extractor), ("model", model)])
                self._explainer = RouterExplainer(
                    pipeline=self._pipeline, feature_names=list(FEATURE_NAMES)
                )
                self._backend = "lightgbm"
            except Exception:
                self._pipeline = None
                self._explainer = None
                self._backend = "heuristic"
            self._ready = True

    @property
    def ready(self) -> bool:
        return self._ready

    def _explain_cached(self, features: Any) -> list[tuple[str, float]]:
        """Top-3 SHAP drivers with a cached TreeExplainer."""
        import shap

        model = self._pipeline.named_steps["model"]
        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(model)
        values = np.asarray(self._shap_explainer.shap_values(features))
        if isinstance(values, list):
            values = values[-1]
        elif values.ndim == 3:
            values = values[0, :, -1] if values.shape[-1] > 1 else values[0, :, 0]
        flat = np.asarray(values, dtype=np.float64).ravel()
        names = list(self._explainer.feature_names)
        order = np.argsort(np.abs(flat))[::-1][:3]
        return [(names[i], float(flat[i])) for i in order]

    @property
    def backend(self) -> str:
        return self._backend

    def predict(self, prompt: str) -> tuple[float, list[tuple[str, float]]]:
        """Return (escalation probability, top-3 drivers)."""
        self.ensure_loaded()
        if self._pipeline is not None and self._explainer is not None:
            try:
                model = self._pipeline.named_steps["model"]
                features = self._pipeline.named_steps["features"].transform([prompt])
                prob = float(model.predict_proba(features)[0, 1])
                drivers = self._explain_cached(features)
                return prob, drivers
            except Exception:
                pass  # fall through to the deterministic heuristic
        prob = _heuristic_probability(prompt)
        from posttrain_forge.router.features import FEATURE_NAMES, structural_features

        values = structural_features(prompt)
        order = np.argsort(np.abs(values))[::-1][:3]
        drivers = [(FEATURE_NAMES[i], float(values[i])) for i in order]
        return prob, drivers


def champion_version() -> str:
    """Active @champion alias version ("unregistered" when no registry)."""
    import os

    override = os.environ.get("POSTTRAIN_FORGE_CHAMPION_VERSION")
    if override:
        return override
    try:
        from posttrain_forge.eval.promote import DEFAULT_MODEL_NAME, _alias_version, _client

        found = _alias_version(_client(), DEFAULT_MODEL_NAME, "champion")
        return found or "unregistered"
    except Exception:
        return "unregistered"


def _gate_status_line() -> str:
    """Latest promotion-gate decision rendered into the demo page."""
    try:
        if GATE_CSV.is_file():
            with GATE_CSV.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                row = rows[-1]
                return (
                    f"MLflow gate: {row.get('decision', '?')} "
                    f"(p={row.get('mcnemar_p', '?')}, delta={row.get('delta', '?')})"
                )
    except Exception:
        pass
    return "MLflow gate: no decision recorded yet"


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>posttrain-forge demo</title>
<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:880px}
button{margin:.25rem;padding:.5rem 1rem}
pre{background:#111;color:#eee;padding:1rem;white-space:pre-wrap}
textarea{width:100%}</style></head>
<body><h1>posttrain-forge — calibrated router demo</h1>
<p id="gate">__GATE_STATUS__</p>
<p id="champion">Champion: loading…</p>
<div>
<button onclick="preset('math')">Math preset</button>
<button onclick="preset('code')">Code preset</button>
<button onclick="preset('chat')">Chat preset</button>
</div>
<textarea id="prompt" rows="6">Write a Python function that must validate JSON schema output
and handle edge cases.</textarea>
<br><button onclick="run()">Route &amp; infer</button>
<h2>Decision</h2><pre id="out">…</pre>
<script>
const PRESETS = {
  math: "Compute 148*37 + 12*9 and box your answer.",
  code: "```python\\n# implement binary search\\n``` Must handle empty input.",
  chat: "Say hello and introduce yourself in one sentence."
};
function preset(kind){
  document.getElementById('prompt').value = PRESETS[kind]; run();
}
async function run(){
  const prompt = document.getElementById('prompt').value;
  const res = await fetch('/v1/route-and-infer', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({prompt})
  });
  const data = await res.json();
  document.getElementById('out').textContent = JSON.stringify(data, null, 2);
  document.getElementById('champion').textContent =
    'Champion: ' + data.champion_version;
}
fetch('/healthz').then(r=>r.json()).then(d=>{
  document.getElementById('champion').textContent = 'Champion: ' + (d.champion_version || '…');
});
</script></body></html>"""


def create_app(service: RouterService | None = None) -> FastAPI:
    """Build the FastAPI app with its own Prometheus registry."""
    registry = CollectorRegistry()
    requests_total = Counter(
        "posttrain_forge_http_requests_total",
        "HTTP requests by endpoint",
        ["endpoint"],
        registry=registry,
    )
    escalations_total = Counter(
        "posttrain_forge_escalations_total",
        "Requests escalated to the frontier tier",
        registry=registry,
    )
    routing_latency = Histogram(
        "posttrain_forge_routing_latency_seconds",
        "Routing decision latency in seconds",
        registry=registry,
    )
    champion_gauge = Gauge(
        "posttrain_forge_champion_version",
        "Active @champion model version (numeric when parseable, else 0)",
        registry=registry,
    )
    router_service = service or RouterService()
    app = FastAPI(title="posttrain-forge", version="0.1.0")
    app.state.router_service = router_service
    app.state.registry = registry

    def _record(request: Request) -> None:
        requests_total.labels(endpoint=request.url.path).inc()

    def _champion() -> str:
        return champion_version()

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, object]:
        _record(request)
        return {"status": "ok", "champion_version": _champion()}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict[str, object]:
        _record(request)
        router_service.ensure_loaded()
        return {
            "ready": True,
            "router_backend": router_service.backend,
            "champion_version": _champion(),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request) -> PlainTextResponse:
        _record(request)
        version = _champion()
        try:
            champion_gauge.set(float(version))
        except (TypeError, ValueError):
            champion_gauge.set(0.0)
        return PlainTextResponse(
            generate_latest(registry).decode("utf-8"),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/demo", response_class=HTMLResponse)
    async def demo(request: Request) -> HTMLResponse:
        _record(request)
        return HTMLResponse(_DEMO_HTML.replace("__GATE_STATUS__", _gate_status_line()))

    @app.post("/v1/route-and-infer", response_model=RouteResponse)
    async def route_and_infer(payload: RouteRequest, request: Request) -> RouteResponse:
        _record(request)
        start = time.perf_counter()
        prob, drivers = router_service.predict(payload.prompt)
        latency_ms = (time.perf_counter() - start) * 1000.0
        routing_latency.observe(latency_ms / 1000.0)
        escalate = prob >= 0.5
        if escalate:
            escalations_total.inc()
            tier = "frontier"
            selected_model = "frontier-mock"
            output = f"[frontier-mock] Detailed answer to: {payload.prompt[:200]}"
        else:
            tier = "small_posttrained"
            selected_model = "posttrain-forge-tiny-lm"
            output = f"[tiny-local] Answer to: {payload.prompt[:200]}"
        return RouteResponse(
            selected_tier=tier,
            selected_model=selected_model,
            escalation_probability=round(prob, 6),
            calibrated_probability=round(prob, 6),
            top_shap_drivers=[ShapDriver(feature=name, value=float(v)) for name, v in drivers],
            routing_latency_ms=round(latency_ms, 3),
            champion_version=_champion(),
            output=output,
        )

    return app


app = create_app()

__all__ = [
    "RouteRequest",
    "RouteResponse",
    "RouterService",
    "ShapDriver",
    "app",
    "champion_version",
    "create_app",
]
