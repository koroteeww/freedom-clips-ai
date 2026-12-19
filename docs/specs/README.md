# Multilingual Dub Workflow - Specs

A resumable command turns a video into a well-timed dub in another language, with a human review after each stage that needs judgment.
The method follows [Spec-Driven Development](https://specdriven.ai/): a shared [constitution](constitution.md), then a specification, plan and tasks for each part.

| Spec | Part | Depends on | Requirements | Tasks |
|---|---|---|---|---|
| [001-keys-and-runs](001-keys-and-runs/specification.md) | Keys, Runs and Spending | none | R1, R15, R16, R17, R18, R19 | T001-T005 |
| [002-transcript-and-cast](002-transcript-and-cast/specification.md) | Transcript and Cast | 001 | R2, R3, R4, R6 | T006-T011 |
| [003-translation-and-voices](003-translation-and-voices/specification.md) | Translation and Voices | 001, 002 | R5, R7, R8, R9, R11 | T012-T018 |
| [004-mix-and-report](004-mix-and-report/specification.md) | Mix, Render and Report | 002, 003 | R10, R12, R13, R14 | T019-T023 |
| [005-webrtc-preview](005-webrtc-preview/specification.md) | WebRTC Preview | 001 | R20 | T024-T025 |
| [006-three-language-proof](006-three-language-proof/specification.md) | Three-Language Proof | 002, 003, 004 | all | T026-T029 |

## Why

The July English dub of the Tretyakov film was made by separate scripts, some of which are no longer in the repository.
Measurements of its output show why it should not be the base for new languages:

| Finding | Measured value |
|---|---|
| Lines that needed more than 1.35x speed to fit their slot | 381 of 713 |
| Lines that needed 2x or more | 120 of 713 |
| Old subtitle start versus the spoken start in the test part | up to 9.1 s too early |
| Loudness of the finished dub | -23.0 LUFS |
| Loudness of the film's own sound in the test part | -17.2 LUFS |

The timing error is in the transcript, so joining the audio more exactly could not fix it.
`transcribe_ru_diarized_srt_openai.py` splits a long segment into subtitle lines in proportion to their character count, which ignores the pauses between sentences.

The services behind those scripts are also closing.
OpenAI shuts down `gpt-4o-mini-tts`, `tts-1` and `tts-1-hd` on 2027-01-06, and `gpt-4o-transcribe-diarize` and `whisper-1` on 2027-02-26.
The repository has no code that detects whether a speaker is male or female; the old labels were assigned outside it.

## Key decisions

- **Test part is 51:00-54:00 of the original 720p `Tretyakov.mp4`.** (session-settled: user-directed — chosen over the July MP3's timeline: the original video is the reference) Governs R1.
- **English is redone along with Hindi and German.** (session-settled: user-directed — chosen over testing only Hindi and German: it allows a direct comparison with the July dub) Governs R7.
- **Male/female detection is part of the workflow.** (session-settled: user-directed — chosen over reusing the old labels: no code exists that can produce them for another film) Governs R4, R6.
- **The WebRTC tool is a preview, not a stage.** It translates live and cannot follow an approved script. Governs R20.

## Workflow

```mermaid
flowchart TB
  V[Source video and time range] --> P[prepare: cut part, words, lines]
  P --> C[prepare: speakers and male/female labels]
  C --> R1{Ivan checks transcript and cast}
  R1 --> T[translate: text within each line's time]
  T --> R2{Ivan checks translation}
  R2 --> A[audition: same lines in each voice engine]
  A --> R3{Ivan picks engine and voices}
  R3 --> S[voice: speak each line, transcribe back]
  S --> F{Fits within 1.25x?}
  F -->|no, up to 2 times| T2[request shorter line]
  T2 --> S
  F -->|yes| R4{Ivan checks shortened and mismatched lines}
  R4 --> M[render: place lines, lower film sound, set loudness]
  F -->|still no| X[name the line and stop]
  M --> Q[report: timing, speed, loudness, wording, cost]
```

Each run has one folder. Files that Ivan may edit are marked.

| File | Written by | Editable |
|---|---|---|
| `lines.json` with word-based times, Russian text, speaker | `prepare` | yes |
| `cast.json` with each speaker's label, pitch evidence and voice per language | `prepare`, `audition` | yes |
| `<lang>/translation.json` | `translate` | yes |
| `<lang>/voice/` and `<lang>/manifest.json` | `voice` | no |
| `<lang>/` finished MP4, SRT, dub audio, report | `render`, `report` | no |
| `costs.jsonl` | every paid call | no |

The manifest keeps the fields that `lines_from_manifest` already reads.

## Out of scope

- No full-film render. The full film is a later run of the finished command.
- No voice cloning, lip-sync, dubbing web interface or burned-in subtitles. The WebRTC preview (R20) is the only browser page.
- No publishing. Rights and consent for the film are outside this plan.

### Deferred

- Matching speaker labels across chunks of a full-length film. OpenRouter advises splitting long recordings, and each chunk gets its own labels.
- Separating the original speech from the music so that no Russian is heard under the dub.
- Removing `tretyakov_translate_tts_kdenlive.py` once the new command is accepted.

### Considered and not built

- A date check that blocks closing models. The API reports a closed model clearly. Reconsider if a provider silently substitutes another model.
- Automatic switching to another voice provider during a run. It would mix voices within one film. Reconsider for unattended runs.
- A trained male/female classifier. Pitch separated all 25 July lines of the test part. Reconsider if children or low female voices are mislabelled.

## Risks

| Risk | Response |
|---|---|
| OpenAI's old voices close 18 days after this plan's date | They are only a comparison. The dub never depends on them (KTD6). |
| `gpt-realtime-2.1-mini` rephrases or comments instead of reading | R11's check catches it, and the audition compares engines on the same lines. |
| Whisper misreads Hindi, so a correct line looks wrong | A mismatch is a suspect for listening, not proof of an error. The audition sets the threshold per language. |
| Speaker detection splits one person into two, or merges narrator and actress | Both are female in the test part, so pitch cannot catch it. `cast.json` is reviewed before translation. |
| Film audio is sent to OpenRouter and its provider | Only the cut part is sent. The README states which stages send data and where. |
| The conda Python has `openai` 2.54 while the repository needs 3.10 or newer | Work in a project `.venv`. |

## Alternatives considered

- **Adopt pyVideoTrans.** It already covers transcription, translation, voices and timing, and a copy is on this PC. Its GPL v3 licence prevents copying code into this MIT repository, and it would replace the alignment code that already works here.
- **Adopt masis-dub.** It has an Apache licence and recent commits but only 43 stars, and it focuses on cloning the original voices, which is out of scope.
- **Local speaker detection with sherpa-onnx or pyannote.** Both avoid sending audio out. They add model downloads, and pyannote also needs a Hugging Face account. This is the fallback if KTD4's candidates mislabel the test part.

## Sources

- OpenAI closing dates and replacements: https://developers.openai.com/api/docs/deprecations
- OpenAI speech guide: https://developers.openai.com/api/docs/guides/text-to-speech
- OpenRouter speech: https://openrouter.ai/docs/guides/overview/multimodal/tts.md
- OpenRouter transcription: https://openrouter.ai/docs/guides/overview/multimodal/stt.md
- pyannote model terms: https://huggingface.co/pyannote/speaker-diarization-community-1
- sherpa-onnx: https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html
