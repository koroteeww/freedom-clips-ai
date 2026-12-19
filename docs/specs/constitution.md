# Constitution

Rules that every spec in this folder follows. `AGENTS.md` applies as well.

## Principles

- The film belongs to its author and the people in it. Never cut a thought, distort a meaning or change the picture to make a dub fit.
- A person approves the transcript and cast, the translation, the voices and the changed lines before the next stage uses them.
- Every dub says that its voices are AI-generated.

## Security and privacy

- Keys come only from the environment or a git-ignored `.env`. They never appear in code, logs, reports or tests.
- This repository is public. Films, transcripts, run folders and local paths stay out of it.
- Each stage that sends audio or text to a service says so in the documentation.

## Money

- A run stops at its spending limit, $5 by default.
- Every paid call is recorded with its model, tokens, finish reason and cost.
- Tests never call a paid service.

## Engineering

- Python 3.10 or newer, the standard library where practical, and ffmpeg for all media work.
- Shared behavior lives in `freedom_clips/`. Top-level scripts are thin commands.
- Default prompts name no film, topic, country or language.
- Every behavior change comes with a test that fails without it.

## How specs are used

1. Change the specification first, then the plan and tasks, then the code.
2. Each task is one commit. All specs ship in one pull request.
3. A spec is finished when its "Accepted when" list holds.
4. Requirement, decision and task numbers are never reused.
