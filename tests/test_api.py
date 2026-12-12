"""FastAPI serving endpoints and full CLI wiring (CPU-safe, deterministic)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from posttrain_forge.api.app import RouterService, create_app  # noqa: E402
from posttrain_forge.cli import main as cli_main  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_healthz_and_readyz(client: TestClient) -> None:
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    ready = client.get("/readyz")
    assert ready.status_code == 200
    body = ready.json()
    assert body["ready"] is True
    assert body["router_backend"] in ("lightgbm", "heuristic")


def test_route_and_infer_schema_and_tiers(client: TestClient) -> None:
    response = client.post(
        "/v1/route-and-infer",
        json={"prompt": "```python\nWrite a function that must validate JSON schema\n```"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["selected_tier"] in ("small_posttrained", "frontier")
    assert 0.0 <= body["calibrated_probability"] <= 1.0
    assert len(body["top_shap_drivers"]) == 3
    for driver in body["top_shap_drivers"]:
        assert driver["feature"] and isinstance(driver["value"], float)
    assert body["routing_latency_ms"] >= 0
    assert body["output"]


def test_route_and_infer_validation(client: TestClient) -> None:
    assert client.post("/v1/route-and-infer", json={"prompt": ""}).status_code == 422
    assert client.post("/v1/route-and-infer", json={}).status_code == 422


def test_demo_page(client: TestClient) -> None:
    response = client.get("/demo")
    assert response.status_code == 200
    text = response.text
    assert "Math preset" in text and "Code preset" in text and "Chat preset" in text
    assert "/v1/route-and-infer" in text
    assert "MLflow gate:" in text


def test_metrics_prometheus(client: TestClient) -> None:
    client.post("/v1/route-and-infer", json={"prompt": "Hello?"})
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "posttrain_forge_http_requests_total" in text
    assert "posttrain_forge_routing_latency_seconds" in text
    assert "posttrain_forge_champion_version" in text


def test_router_service_heuristic_fallback() -> None:
    service = RouterService()
    prob, drivers = service.predict("What is 2+2?")
    assert 0.0 <= prob <= 1.0
    assert len(drivers) == 3


def test_cli_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main(["--version"])
    assert excinfo.value.code == 0
    assert "posttrain-forge" in capsys.readouterr().out


def test_cli_train_sft_runs_tiny(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["train-sft", "--tiny", "--epochs", "2"]) == 0
    assert "sft:" in capsys.readouterr().out


def test_cli_serve_uses_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    import posttrain_forge.cli as cli_module

    calls: dict[str, object] = {}

    class FakeUvicorn:
        @staticmethod
        def run(app: object, host: str, port: int) -> None:
            calls["host"] = host
            calls["port"] = port
            calls["app"] = app

    monkeypatch.setitem(__import__("sys").modules, "uvicorn", FakeUvicorn)
    assert cli_module.main(["serve", "--host", "127.0.0.1", "--port", "18099"]) == 0
    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 18099
    assert calls["app"] is not None
