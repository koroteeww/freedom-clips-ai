# 001 Keys, Runs and Spending - Tasks

Tasks run in this order. Each ends in one commit with its tests.

- T001. Shared `.env` reader, models read at call time, one client function
- T002. Key scan over tracked and new files; `.env.example`; local empty `.env`; optional dependency groups
- T003. Run folder, frame-accurate cut with source offset, `dub_runs/` ignored
- T004. Cost record, spending limit, token-limit stop
- T005. `dub_video.py prepare` with progress lines, log and JSON summary

## Tests for T001 to T002

- A key present in both the environment and `.env` resolves to the environment value.
- A model set only in `.env` is the one used by the clip scripts.
- A missing key raises an error that names the variable and the `.env` file.
- A quoted value and a commented line in `.env` are read correctly.
- A new, uncommitted file with a fake key-shaped string is detected, and the failure text does not contain the string.
- The placeholder in `.env.example` is not reported.

## Tests for T003 to T005

- A part from 51:00 to 54:00 of a generated video is 180 s long within one frame.
- An end time before the start, or past the end of the video, gives a clear error.
- A changed input invalidates only the results that depend on it.
- With a $0.10 limit and $0.09 recorded, a call estimated at $0.02 is refused.
- A speech response without usage data adds an estimated cost.
- A third `length` finish reason stops the run and keeps finished work.
