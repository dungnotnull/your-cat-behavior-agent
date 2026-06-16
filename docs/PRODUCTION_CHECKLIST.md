# Production Checklist

This checklist covers the production hardening implemented for cat-behavior-agent.

## Logging

- [x] Structured console logging via `agent.utils.logging_config.configure_logging()`.
- [x] Rotating file logs: `logs/cat_behavior_agent.log` (10 MB x 5 backups).
- [x] Rotating error logs: `logs/cat_behavior_agent.errors.log` (ERROR+ only).
- [x] Optional webhook alerting via `ALERT_WEBHOOK_URL` (`agent.utils.alerting.WebhookAlertHandler`).

## Containerization

- [x] `docker/Dockerfile` based on `python:3.12-slim` with ffmpeg, libsndfile1, portaudio.
- [x] Non-root user (`agentuser`, uid 1001) and healthcheck endpoint.
- [x] `docker/docker-compose.yml` with CPU/memory limits, json-file log rotation, and restart policy.
- [x] Optional GPU profile (`cat-behavior-agent-gpu`) and Ollama profile.

## Resource Limits

| Service | CPU limit | Memory limit |
|---------|-----------|--------------|
| cat-behavior-agent | 2.00 | 4 GB |
| cat-behavior-agent-gpu | 4.00 | 8 GB + 1 GPU |
| ollama | 4.00 | 8 GB |

## CI/CD

- [x] `.github/workflows/ci.yml`: lint (flake8), format check (black), pytest, Docker build & push to GHCR.
- [x] `requirements-dev.txt` for CI dependencies.
- [x] CI runs with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_WAV2VEC2=false`, `PRIVACY_MODE=true`, `DISABLE_BART=true`.

## Observability

- [x] Prometheus `/metrics` endpoint compatible with dockprom-enhanced.
- [x] Health endpoint `/health` for Docker healthcheck.
- [x] Per-session benchmark feed for ai-benchmark-agent quality tracking.

## API / Entry Points

- [x] FastAPI server with `/docs`, `/api/v1/analyze/*`, `/api/v1/cats/*`, `/api/v1/knowledge/update`, `/api/v1/shared/knowledge`.
- [x] Click CLI: `analyze`, `listen`, `profile`, `history`, `update-knowledge`, `cost-report`, `serve`.

## Safety

- [x] Audio quality gate rejects silent/short/out-of-range input.
- [x] Cat-audio heuristic warns on low-confidence input.
- [x] Safety gates force high urgency for pain/territorial warnings.
- [x] LLM prompts explicitly forbid medical diagnosis and medication advice.
