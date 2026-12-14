# HackerRank Orchestrate December 2026 — Solution (`code/`)

Agentic campaign budget allocation system using local Ollama (`qwen2.5-coder:3b`), strictly grounded in `as_of`-filtered SQLite evidence, deterministic metric/constraint calculators, and FFmpeg/Pillow creative metadata inspection.

## Setup

1. Python 3.10+ (tested on Python 3.14.3).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure `ffmpeg` and `ffprobe` are on `PATH` (for video metadata/frame extraction).
4. Ensure Ollama is running locally with `qwen2.5-coder:3b`:
   ```bash
   ollama pull qwen2.5-coder:3b
   ```

## Reproduce `output.csv`

From the repository root:

```bash
python -m code.main --model qwen2.5-coder:3b --output output.csv
```

The runner is fully resumable via per-case traces in `code/agent/traces/<case_id>.json`.

## Run Evaluator & Reports

From the repository root:

```bash
python -m code.evaluation.main --requests dataset/marketing_requests.csv --output output.csv
```

Outputs:
- `code/evaluation/evaluation.md` — one verdict per scored `case_id` across Evidence, Reasoning, and Decision checks.
- `code/evaluation/usage_report.md` — model call counts, prompt/completion tokens, averages, and estimated cost (`$0.00`, local Ollama).

## Architecture

- `code/data/` — Read-only SQLite access (`mode=ro`) with mandatory `as_of` and `delivery_date` cutoffs, CSV request loader, and markdown brief parser.
- `code/metrics/` — Deterministic calculators for `cost_per_outcome`, `net_value`, `max_confirmed_outcomes`, secondary operators (`<=`, `>=`), scope eligibility, `ad_limits`, and `remaining_capacity`.
- `code/creative/` — Media discovery, Pillow/FFprobe metadata, FFmpeg frame extraction, `video_segment_metrics` integration, provider-independent `VisionInspector` (`NullVisionInspector` fallback), and SHA-256 persistent cache.
- `code/agent/` — Replaceable `LLMProvider` (`OllamaLLMProvider`), `EvidencePackBuilder`, prompts, strict validator with retry feedback, resumable orchestrator, and compact LF CSV writer.
- `code/evaluation/` — Deterministic evaluator and usage report generator.

## Nondeterminism & Cost

- Uses local Ollama (`qwen2.5-coder:3b`, `temperature=0.0`, `$0.00` API cost). Minor variations across Ollama versions or hardware are possible; every LLM call and retry is recorded in `code/agent/traces/<case_id>.json`.
