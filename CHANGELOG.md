# Changelog

## Unreleased

- Added `dub_video.py prepare`, the first stage of the multilingual dub workflow described in `docs/specs/`. It cuts a frame-accurate part of a video into a resumable run folder under `dub_runs/`, then writes its transcript with measured times, its speakers, and a male or female label for each. Voices are compared on your computer, so one person keeps one name through a long film. The sound of the part is sent to OpenRouter for speaker labels, unless `--labels` supplies them.
- Added the `translate`, `audition`, `choose` and `voice` stages to `dub_video.py`. Translation knows each line's time, speaker and male or female voice. Lines that are too long are reworded before they are sped up, and every recording is transcribed back and compared with its text. Voices: OpenAI `gpt-realtime-2.1-mini`, and Gemini and ElevenLabs through OpenRouter.
- The `voice` stage saves what Whisper heard after every 40 recordings, and shortened wording before the check, so a stopped run loses little. `--no-check` skips the check, to hear the film sooner; the report says how many lines were checked.
- Added the `render` and `report` stages. The original voice is removed with Demucs, on your computer, and the music stays; `--keep-voice` keeps the original voice quietly under the dub. Long films are separated in pieces, and singing is left as it is. The result is as loud as the film, and every finished dub is measured. Files say that their voices are AI-generated.
- `build_exact_dub_mp3_from_manifest.py` now uses the same code as `dub_align_video.py`. It names lines that do not fit instead of cutting them, and writes `dub_full_exact.mp3`. `--translated_json` and `--srt` are accepted but no longer needed. `--chunk_seconds`, `--sample_rate`, `--force` and `--delete_work` are gone.
- Added `webrtc_preview/`, a local page for a quick live translation in English, Spanish, German or Hindi.
- An OpenAI answer cut by its output limit now raises an error instead of paying for a second request.
- `transcribe_ru_diarized_srt_openai.py` times each sentence by the words that were heard. Before, it guessed from text length and could be several seconds wrong after a pause. It now needs `pip install -e .[dub]`. `--keep_hallucination_filter` is also available under the clearer name `--keep_subtitle_credits`.
- Keys and the model name are read the same way by every script, from the environment or `.env`. `OPENAI_MODEL` in `.env` was ignored before. A test stops API keys from being committed.
- Added `dub_align_video.py` and `freedom_clips/dub_align.py`: the dub drives the video timeline. Pauses are used first, then the dub is sped up and/or the video slowed within limits. Each video slice is measured after rendering and the audio cut to match, so A/V stays sample-accurate. The background audio is time-warped too, and the subtitles are re-timed. A line that can't fit at the limits may start the next line up to `--max-line-delay` later rather than being trimmed. Manifests still work after the project folder has moved.
- Merged the 0.2.0 package refactor into the GitHub repository.
- Removed `noimg.py` and `ai_montage_clips.py`; `ai_viral_montage_clips.py` replaces both (original footage only).
- Kept the dubbing/transcription tools (`realtime_dub_mp4.py`, `transcribe_ru_diarized_srt_openai.py`, `tretyakov_translate_tts_kdenlive.py`, `build_exact_dub_mp3_from_manifest.py`) unchanged.
- `run_ai_opusclip_simple.py` now takes `--video` and `--language` instead of hardcoded paths, and accepts any Whisper language code.
- Added `.env.example`; tightened `.gitignore` (secrets, plan cache, archives, scratch SRTs).
- **Breaking:** `ai_opusclip.py --en/--hi` replaced by `--srt/--secondary-srt`; 0.1.x plan JSON files are not accepted.

## 0.2.0 — 2026-09-10

- Made continuous clip planning topic-agnostic and language-agnostic.
- Replaced language-specific JSON fields with `title`, `hook_text`, `caption`, and `why_selected`.
- Removed generated-art logic from the production montage pipeline.
- Hooks now appear over original footage while original audio starts immediately.
- Added synchronized video `setpts` + audio `atempo` speed handling.
- Fixed timestamp rounding overflow.
- Added natural cue-boundary fitting and explicit overlap control.
- Added strict JSON Schema planning via the OpenAI Responses API.
- Added plan caching, plan-only mode, and render-only mode.
- Added timestamp-overlap alignment for optional secondary SRT files.
- Centralized Pillow text overlays and ffmpeg rendering.
- Added post-render duration validation.
- Added automated tests and agent-oriented project documentation.

## 0.1.0

Initial MVP release:

- `ai_opusclip.py`: OpusClip-like continuous viral clips from SRT
- `ai_montage_clips.py`: montage clips from 5–10 second speech moments
- `realtime_dub_mp4.py`: OpenAI Realtime Translation dubbing for MP4
- Hindi hooks and Hindi-first workflow
- ffmpeg-only rendering pipeline
