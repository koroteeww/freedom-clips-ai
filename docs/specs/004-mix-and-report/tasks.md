# 004 Mix, Render and Report - Tasks

Tasks run in this order. Each ends in one commit with its tests.

- T019. Alignment without hidden delays; missing or dropped lines become errors
- T020. Film sound lowered over original and dubbed speech, with a limiter
- T021. Two-pass loudness, language tag and AI-voice title
- T022. Exact-join script reduced to a thin command over the same code
- T023. Quality report in JSON and Markdown
- T024. Original voice removed with Demucs, once per part; `--keep-voice` keeps the earlier mix

## Tests for T019 to T022

- Covers AE3. A line still needing 1.4x after two rewrites stops the render and is named.
- Background tone is at full level where nobody speaks and at least 10 dB lower under speech.
- With a dubbed line 1.4 s shorter than the original, the film sound stays lowered until the original speech ends.
- A 7.0 s dub in a 5.0 s slot stops the render instead of delaying the next line.
- Two loud inputs produce a true peak at or below -1 dBTP.
- A missing audio file stops the render instead of leaving silence.
- Audio and video lengths of a generated 20 s clip differ by less than 20 ms.
- Existing `dub_align_video.py` defaults and tests keep working.

## Tests for T024

- The film's own tone is gone under every line, dubbed or not, and at full level between lines.
- The separation runs once for several dubs, shows progress, and leaves no file when it fails.

## Tests for T023

- Hindi words with vowel signs stay whole when text is split into words.
- A dub that is 6 dB too quiet is reported as outside the loudness target.
- A line placed 1.4 s late appears in the list with its time.
- A line that starts 1.4 s late, a dub that is 6 dB too quiet and a line marked for listening are all named.
