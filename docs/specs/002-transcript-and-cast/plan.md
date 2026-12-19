# 002 Transcript and Cast - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## Decisions

- KTD2. **Local Whisper supplies the words and their times.** `faster-whisper` `medium` matched 97% of the old Russian transcript's words in the test part, and it runs offline from the existing cache. `gpt-transcribe` is cheaper to call but its documentation lists no word times.
- KTD3. **Pitch decides male or female, locally.** Median voice pitch in the test part was 79-89 Hz for every male line and 173-236 Hz for every female line. Below 140 Hz is male, above 160 Hz is female, and anything between is unknown. The decision is made per speaker from all of that speaker's lines, and a line that disagrees with its speaker is marked for review.
- KTD4. **Speaker labels come from OpenRouter transcription with `diarize`.** (session-settled: user-directed — chosen over `gpt-4o-transcribe-diarize`: that model closes on 2027-02-26) The first candidate is `elevenlabs/scribe-v2`, whose OpenRouter listing shows word times and speaker labels. `microsoft/mai-transcribe-2.5` is the second, because its listing also accepts `diarize`. Its text is not used; only speaker labels are mapped onto KTD2's words by time.

## Transcript with real word times

**Goal:** Lines begin and end where the person actually speaks.

**Files:** `freedom_clips/dubbing/transcript.py`, `transcribe_ru_diarized_srt_openai.py`, `tests/test_dub_transcript.py`

**Approach:**

1. Get words with times from local Whisper, with the model cache read offline.
2. Build lines from sentence ends and pauses, and use word times for both edges.
3. Listen a few seconds beyond each edge of the part to find sentences cut by the edges, and mark them as R3 requires.
4. Accept a corrected transcript and keep the measured times by matching its words to the heard words.
5. Move the reusable parts of the old script here: audio extraction, segment parsing and the subtitle-credit filter.
6. Keep the old script as a thin command. Replace its character-share timing, and correct `--keep_hallucination_filter`, whose name says the opposite of what it does.

**Order of proof:** Start with a failing test that reproduces the character-share timing error.

## Speakers and male/female labels

**Goal:** Each line has a speaker and a label that can choose a voice.

**Files:** `freedom_clips/dubbing/cast.py`, `tests/test_dub_cast.py`

**Approach:**

1. Request speaker labels for the cut part and map them to lines by word overlap.
2. Measure pitch on voiced frames inside each line.
3. Decide each speaker's label by KTD3 and write the evidence to `cast.json`.
4. Let `cast.json` edits merge, split or rename speakers. Later stages read only this file.
5. Import existing speaker labels from a subtitle or JSON file with a time offset, so this stage can run without the paid call.
