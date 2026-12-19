# 001 Keys, Runs and Spending - Specification

**Depends on:** none

## User story

As the person making a dub, I want to start, stop and continue a run safely, so that no key leaks, no paid work is repeated and no run costs more than I allowed.

## Requirements

- R1. The command dubs a whole video or a part given by start and end time, measured on the source video.
- R15. The run pauses for human review after transcript and cast, after translation, after the voice audition, and after voicing, when shortened lines and wording mismatches are listed.
- R16. Rerunning continues from saved results and does not pay again for unchanged lines.
- R17. Keys are read only from the environment or a git-ignored `.env`, and a test fails when a tracked file contains a key.
- R18. Each run records cost, token use and finish reason per paid call and stops at a spending limit, $5 by default.
- R19. Long stages print position, total and elapsed time while they run.

## Clarifications

- **No key is set.** Stages that make no paid call still work. A paid stage names the missing variable.
- **The time range is wrong.** An end before the start, or past the end of the video, stops before any file is written.
- **A paid response reports no usage.** Its cost is estimated from a price table and counted.
- **The run is interrupted.** Finished lines are kept, and the next start continues from the first unfinished one.

## Accepted when

- The scan passes on the repository, and render-only clip commands still run with no key set.
- Interrupting a stage and repeating it continues from the next unfinished line.
