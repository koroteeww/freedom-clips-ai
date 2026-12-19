# 002 Transcript and Cast - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## Decisions

- KTD2. **Local Whisper supplies the times.** `faster-whisper` `medium` runs offline from the existing cache. In the test part its line starts were right after pauses, where `elevenlabs/scribe-v2` started lines up to 4.8 s early by stretching the first word back over the pause. Audio is decoded by ffmpeg, because the decoder bundled with `faster-whisper` 1.2 fails with the current `av` package.
- KTD3. **Pitch decides male or female, locally.** Median voice pitch in the test part was 79-89 Hz for every male line and 173-236 Hz for every female line. Below 140 Hz is male, above 160 Hz is female, and anything between is unknown. The decision is made per speaker from all of that speaker's lines, and a line that disagrees with its speaker is marked for review.
- KTD4. **Speaker labels come from OpenRouter transcription with `diarize`.** (session-settled: user-directed — chosen over `gpt-4o-transcribe-diarize`: that model closes on 2027-02-26) The first candidate is `elevenlabs/scribe-v2`, whose OpenRouter listing shows word times and speaker labels. `microsoft/mai-transcribe-2.5` is the second, because its listing also accepts `diarize`. Its text is used as well, because it misheard fewer words than Whisper: «пронзительная» against «пройдительная», «Села писать» against «Село писать». Each of its words takes the time of the matching word in KTD2. Without the paid call, Whisper's own text is used.

## Transcript with real word times

**Goal:** Lines begin and end where the person actually speaks.

**Files:** `freedom_clips/dubbing/transcript.py`, `transcribe_ru_diarized_srt_openai.py`, `tests/test_dub_transcript.py`

**Approach:**

1. Get words with times from local Whisper, with the model cache read offline.
2. Build lines from sentence ends and pauses, and use word times for both edges.
3. Listen a few seconds beyond each edge of the part to find sentences cut by the edges, and mark them as R3 requires.
4. Match the words of the better text, from the service or from a corrected transcript, to the heard words and take their times.
5. Move the audio extraction and the subtitle-credit filter here.
6. Keep the old script's request and its splitting of long films until its model closes. Replace its character-share timing with this module, and correct `--keep_hallucination_filter`, whose name says the opposite of what it does.

**Order of proof:** Start with a failing test that reproduces the character-share timing error.

## Speakers and male/female labels

**Goal:** Each line has a speaker and a label that can choose a voice.

**Files:** `freedom_clips/dubbing/cast.py`, `tests/test_dub_cast.py`

**Approach:**

1. Request speaker labels for the part, with the few seconds around it, and give each line the speaker who talks longest in it.
2. Measure pitch on voiced frames inside each line.
3. Decide each speaker's label by KTD3 and write the evidence to `cast.json`.
4. Keep hand edits. A line's speaker is changed in `lines.json`, a speaker's label in `cast.json`.
5. Import existing speaker labels from a subtitle or JSON file with a time offset, so this stage can run without the paid call. Match them by their words, because old subtitle times can be several seconds wrong.
6. Write a readable review page with each line's time, speaker, label, text and marks.
