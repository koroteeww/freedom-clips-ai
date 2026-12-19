# 003 Translation and Voices - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## Decisions

- KTD6. **Two voice adapters, chosen by a listening test.**
  - The *speech* adapter uses the `/audio/speech` request. It serves `google/gemini-3.8-flash-tts` and `elevenlabs/eleven-v4` through OpenRouter, and OpenAI's `gpt-4o-mini-tts` for comparison until 2027-01-06.
  - The *realtime* adapter uses OpenAI's named replacement, `gpt-realtime-2.1-mini`, over WebSocket. OpenAI's pages do not confirm Hindi or German output for it, but one line in each language was read correctly on 2026-12-19. It is a conversational model that may change the wording, so R11 stays important.
  - OpenAI's replacement wins a tie, because Ivan asked for OpenAI voices.
- KTD7. **Fit by meaning first, then by speed.** The order is: use the pause after the line, accept up to 1.1x speed, which is hard to hear, otherwise request a shorter translation at most twice, then speed up within R10. This happens inside the `voice` stage, and both the approved and the shortened text are kept. The picture is not slowed, because that changes the author's film.
- KTD10. **Copy four functions from the MP3 analyzer, not the program.** `loudness`, `words_of`, `transcribe` and `compare` are useful for speech. Tempo, key and spectrum code is for music and would bring in `matplotlib`.

## Translation that fits the time

**Goal:** The translated script sounds natural and can be spoken in the time available.

**Files:** `freedom_clips/dubbing/translate.py`, `freedom_clips/prompts/dubbing.py`, `tests/test_dub_translate.py`, `tests/test_prompts.py`

**Approach:**

1. Send neighbouring lines together through `call_structured_json` with a strict schema.
2. Include each line's speaker label, available seconds and glossary terms.
3. Read the glossary from a file per project, because default prompts must stay neutral about topic and country. Each translated line remembers what it was made from, so a changed term or source line affects only the lines that use it.
4. Start from an approximate speaking rate per language, and use the rate measured in the audition for the later shorter-rewrite requests.
5. Add the shorter-rewrite request used by the fit loop.
6. Make every request inside `call_structured_json`, including retries and its plain-JSON fallback, pass the limit check and cost record from spec 001.
7. Treat the Responses API's `incomplete` status with reason `max_output_tokens` as a `length` finish, and do not send the fallback request after it.

## Voice adapters and audition

**Goal:** The best available voices are chosen by listening, then used for every line.

**Files:** `freedom_clips/dubbing/voices.py`, `freedom_clips/dubbing/speech_check.py`, `tests/test_dub_voices.py`

**Approach:**

1. Build the speech and realtime adapters behind one small interface that returns WAV audio.
2. Audition two lines of every speaker per language in each engine, with a different voice for each speaker.
3. Produce labelled samples and a table of wording match, natural length, cost and response time.
4. Save Ivan's choice of engine and voices in `cast.json`. Several engines can be chosen for one language and are kept side by side, because the final choice is made on a longer part. Wording shortened for one engine never changes the approved translation.
5. Transcribe every voiced line back with spec 002's local Whisper, joining the lines into one recording because that is several times faster. Compare by characters, because Whisper spells Hindi words in its own way. Then voice a mismatched line once more, keep the better of the two, and mark it for listening if it still differs.
6. Trim silence at the edges of each voiced line, then run the fit in KTD7's order.
7. End the stage with a list of mismatches and of shortened lines, showing the Russian, approved and new text.

**Order of proof:** Prove the realtime adapter on one Hindi and one German line before building the rest of the audition around it.
