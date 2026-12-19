# 004 Mix, Render and Report - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## Decisions

- KTD8. **Reuse `plan_alignment` and `render_alignment` in `audio` mode with a 1.25 limit and no line delay.** By default `plan_alignment` hides an overrun by starting the next line up to 1.0 s late. They already place lines without accumulated drift and have tests. The exact-join script's separate timeline renderer is not carried over; only its overlap mixing idea and join report are.

## Fitting, mix and render

**Goal:** The dub is in time, complete and as loud as the film.

**Files:** `freedom_clips/dubbing/render.py`, `freedom_clips/dub_align.py`, `dub_align_video.py`, `build_exact_dub_mp3_from_manifest.py`, `tests/test_dub_align.py`, `tests/test_dub_render.py`

**Approach:**

1. Build the alignment plan with KTD8's settings, and treat any overrun as AE3's stop.
2. Correct the problems found in `dub_align`:
   - Film sound is dropped by default, so the workflow always passes the original audio.
   - The background stays at one level, so add automatic lowering with short fades. It covers each line's original spoken time from the transcript as well as its dubbed time, so the Russian voice does not return when a dub ends early.
   - Two tracks are added with no peak limit, so add a limiter.
   - A line with no audio becomes silence, and a line starting within 0.05 s of another is dropped with only a warning. Treat both as errors in this workflow.
3. Set loudness with a measured two-pass adjustment.
4. Write the language tag and an "AI-generated voice" title on the audio track.
5. Reduce `build_exact_dub_mp3_from_manifest.py` to a thin command that writes only the dub audio through the same code.

**Patterns to follow:** the measured-duration rendering and existing tests in `freedom_clips/dub_align.py`

## Quality report

**Goal:** Problems are visible without watching the whole result.

**Files:** `freedom_clips/dubbing/quality.py`, `tests/test_dub_quality.py`

**Approach:** Copy the analyzer's loudness function and reuse the speech check from spec 003. Write a JSON report and a short Markdown summary that lists the lines to listen to, with their times.
