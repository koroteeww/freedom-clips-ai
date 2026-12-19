# 005 WebRTC Preview - Specification

**Depends on:** 001

## User story

As the person choosing a language, I want to hear a quick live translation of a clip, so that I can judge it before paying for a full dub.

## Requirements

- R20. The browser-based WebRTC translation is available as a separate quick preview.

## Clarifications

- **No key is set.** The page shows which variable is missing and never shows a key.
- **OpenAI refuses a language.** It is removed from the list and noted in the README.
- **The video is large.** The result is sent from disk, not held in memory.

## Accepted when

- One short clip is translated to German in Chrome. If the API refuses Hindi or German, that language is removed from the list and noted in the README.
