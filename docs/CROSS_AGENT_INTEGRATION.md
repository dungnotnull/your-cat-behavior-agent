# Cross-Agent Integration Guide

The **cat-behavior-agent** is part of Cluster G ??? Multimodal Behavior & Emotion AI Agents.
This document describes how it shares data with sibling agents and exposes observability.

## Sibling Agents

| Folder | Agent | Integration Surface | Data Shared |
|--------|-------|---------------------|-------------|
| 9 | dog-behavior-agent | `GET /api/v1/shared/knowledge`, `POST /api/v1/shared/knowledge/export` | Relevant papers from `SECOND-KNOWLEDGE-BRAIN.md` |
| 14 | dockprom-enhanced | `GET /metrics` | Prometheus counters/gauges |
| 22 | ai-benchmark-agent | `tools/benchmark_feed.py` `POST /api/v1/benchmark/session` | Per-session quality metrics |

## Shared Knowledge

- Endpoint: `GET /api/v1/shared/knowledge` returns JSON of papers relevant to companion-animal vocalization/behavior.
- Export: `POST /api/v1/shared/knowledge/export` writes `../shared/CROSS-AGENT-KNOWLEDGE.md`.
- The `CrossAgentBridge` selects papers with ???2 shared keywords (dog, canine, vocalization, bioacoustics, ML, etc.).

## Prometheus Metrics

The `/metrics` endpoint returns:

- `cat_behavior_sessions_total` (counter)
- `cat_behavior_analysis_errors_total` (counter)
- `cat_behavior_audio_invalid_total` (counter)
- `cat_behavior_pain_detections_total` (counter)
- `cat_behavior_high_urgency_total` (counter)
- `cat_behavior_behavior_label_total{label="..."}` (counter)
- `cat_behavior_profiles_total`, `cat_behavior_known_papers`, `cat_behavior_llm_cost_total_usd`, `cat_behavior_avg_inference_latency_ms` (gauges)

## Benchmark Feed

`tools/benchmark_feed.py` posts analysis sessions to `AI_BENCHMARK_AGENT_URL`.
If the remote agent is unreachable, payloads are queued in SQLite (`*_benchmark_queue.db`) and retried later.

## Operational Variables

- `AI_BENCHMARK_AGENT_URL` ??? target URL for benchmark agent
- `ALERT_WEBHOOK_URL` ??? webhook for ERROR-level log alerts
- `LOG_DIR` ??? directory for rotating logs
