# 2-Minute Demo Script (screen-share)

Total runtime: ~120 seconds. Prereqs: repo cloned, `make test` green locally
(or skip to step 2 with the hosted CI badge).

## 0:00–0:15 — The hook

"Every prompt you send an LLM costs money and latency. **posttrain-forge**
trains a small model to handle most prompts, verifies its RL rewards
deterministically, routes the hard ones to a frontier model with a
calibrated classifier, and only promotes checkpoints that pass statistical
gates. Watch the router decide — live."

## 0:15–0:45 — Live routing (`/demo`)

```bash
make setup && python -m posttrain_forge.cli serve --port 8080
# open http://localhost:8080/demo
```

1. Click **Math preset** → narration: "calibrated probability, tier,
   top-3 SHAP drivers (token_count dominates), champion version — all in
   milliseconds, no API keys."
2. Click **Code preset** → "structural signals (code fences, constraints)
   push this toward the small checkpoint / frontier" (per the live response).
3. Show `GET /metrics` in a terminal tab: Prometheus counters + histogram +
   champion gauge updating per request.

## 0:45–1:15 — The evidence (one terminal)

```bash
make test && make eval-gate     # 100+ tests; gate prints APPROVED with CI/p-values
```

Narrate the four invariants on screen: bootstrap CI low > 0, McNemar p < 0.05,
JSON validity, P99 ≤ SLO. "A noisy win would be **rejected** — here's the
audit CSV every decision lands in."

## 1:15–1:40 — Ship it (Docker/K8s, one command each)

```bash
docker compose up -d            # API + Prometheus (+ mlflow-ui profile)
helm lint infra/helm/posttrain-forge
```

"Ninety seconds to a secured, autoscaling Kubernetes deployment: non-root
UID 10001, HPA 2→10, nightly eval CronJob, optional GPUInferencePool."

## 1:40–2:00 — Close

"One repo: SFT+LoRA/QLoRA, verifiable RLVR (DAPO), a calibrated router, a
statistical promotion gate, and production serving — every number in the
README is backed by a committed CSV and checked in CI. `v1.0.0` drops the
GHCR image and wheels automatically."
