# 005 WebRTC Preview - Plan

Implements [specification.md](specification.md) under the [constitution](../constitution.md).

## WebRTC preview

**Goal:** The live translation page works from this repository without a key in its code.

**Files:** `webrtc_preview/server.py`, `webrtc_preview/static/index.html`, `webrtc_preview/README.md`, `tests/test_webrtc_preview.py`

**Approach:** Bring over the source files and replace the hardcoded key with the shared reader from spec 001 before the first commit. Add Hindi and German to both language lists, and return the finished file from disk instead of reading up to 2 GB into memory.
