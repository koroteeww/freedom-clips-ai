# 004 Mix, Render and Report - Specification

**Depends on:** 002, 003

## User story

As a viewer, I want to hear one clear voice at a steady level with the film's music around it, so that the dub does not distract from the film.

## Requirements

- R10. Speech is never sped up more than 1.25x, and no spoken word is cut off.
- R12. The film's original sound stays audible between lines and stays lowered while either the original or the dubbed voice is speaking.
- R13. Each language produces an MP4, a translated SRT, a separate dub audio file and a quality report.
- R14. Finished files and documentation state that the voices are AI-generated.

## Acceptance examples

- AE3. **Covers R10.** Given a line that still needs more than 1.25x after two rewrites, when rendering is requested, then the command names that line and does not render a cut-off sentence.

## Clarifications

- **The dub ends before the original speaker does.** The film's sound stays lowered until both have finished.
- **A line cannot fit.** Rendering stops and names the line. Nothing is cut off or pushed later.
- **An audio file is missing.** Rendering stops instead of leaving silence.
- **Loud music meets loud speech.** A limiter keeps the peak at or below -1 dBTP.

## Accepted when

- The rendered part plays with every line in `lines.json`, audible music between them and no cut-off words.
- The report covers every entry in Success Criteria that can be measured.
