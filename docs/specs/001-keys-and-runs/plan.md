# 001 Keys, Runs and Spending - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## Decisions

- KTD1. **One staged command over shared modules.** `dub_video.py` is a thin command line over a new `freedom_clips/dubbing/` package, as `AGENTS.md` requires. Stages are `prepare`, `translate`, `audition`, `voice`, `render` and `report`. Ending a stage is what creates the review pause in R15.
- KTD5. **The existing `openai` package calls OpenRouter too.** OpenRouter's speech and transcription guides show it with their base URL, so one client covers both services and no second SDK is added. If `diarize` cannot be passed that way, use the official `openrouter` package for that call only.
- KTD9. **Saved results are keyed by content.** A voiced line's key covers text, voice, model, instructions and language, following `freedom_clips/plan_cache.py`. The July join script reused any file with the right name, which can return stale audio.
- KTD11. **Reuse the `.env` reader already in `run_ai_opusclip_simple.py`.** It moves to a shared module. Model settings are read when a call is made, because `freedom_clips/llm.py` now reads `OPENAI_MODEL` at import, before `.env` is loaded.

## Keys and environment

**Goal:** Every script reads keys the same safe way.

**Files:** `freedom_clips/config.py`, `freedom_clips/llm.py`, `run_ai_opusclip_simple.py`, `ai_opusclip.py`, `ai_viral_montage_clips.py`, `.env.example`, `pyproject.toml`, `requirements.txt`, `tests/test_config.py`, `tests/test_no_secrets.py`

**Approach:**

1. Move the existing `.env` reader into `freedom_clips/config.py`, resolve models at call time, and add one function that returns a client for OpenAI or OpenRouter.
2. List `OPENAI_API_KEY`, `OPENROUTER_API_KEY` and the model settings in `.env.example`.
3. Create a local `.env` with empty values for Ivan to fill in. It is already git-ignored.
4. Add a test that scans tracked files and new files that git does not ignore. It prints only the file and line number, so a key is caught before it is committed.
5. Put `faster-whisper`, `librosa` and the WebRTC packages in optional dependency groups.

## Run folder, command and spending limit

**Goal:** A run can start, stop and continue, and it cannot overspend.

**Files:** `dub_video.py`, `freedom_clips/dubbing/__init__.py`, `freedom_clips/dubbing/project.py`, `freedom_clips/dubbing/costs.py`, `.gitignore`, `tests/test_dub_project.py`, `tests/test_dub_costs.py`

**Approach:**

1. Define the run folder and its JSON files. The default location is `dub_runs/`, which is added to `.gitignore` because its text files are not covered today.
2. Cut the requested part once with a re-encode, so the cut is frame-accurate, and store its offset in the source.
3. Record every paid call before its result is used, with tokens, finish reason and cost.
4. When a response has no usage data, as with raw speech audio, record a conservative estimate from a price table, mark it as estimated and count it toward the limit.
5. Refuse the next call when the limit is reached, and stop after three responses cut by the token limit.
6. Print progress lines, write them to a log, and end each stage with a short JSON summary.

**Patterns to follow:** `freedom_clips/plan_cache.py`, `freedom_clips/ffmpeg.py`
