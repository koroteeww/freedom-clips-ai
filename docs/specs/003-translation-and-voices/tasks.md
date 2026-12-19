# 003 Translation and Voices - Tasks

Tasks run in this order. Each ends in one commit with its tests.

- T012. Translation request with speaker label, time, neighbours and glossary
- T013. Limit checks and cost records inside every structured request
- T014. Speech adapter for OpenAI and OpenRouter
- T015. Realtime adapter, proven on one Hindi and one German line
- T016. Transcribe-back check and one automatic re-voicing
- T017. Audition samples and comparison table
- T018. Fit loop: pause, shorter wording, then speed; list of changed lines

## Tests for T012 to T013

- A response missing one line is rejected and only that line is requested again.
- A truncated response counts as `length` and causes no second paid request.
- A response containing the Russian source text is reported, never voiced.
- Covers AE1. The request for a first-person line carries the speaker's label.
- Changing the glossary invalidates saved translations that contain the changed term.
- Default prompts contain no film, person or country name.

## Tests for T014 to T018

- Raw 24 kHz PCM from a fake server becomes a valid WAV of the expected length.
- A connection closed in the middle of a line raises an error and saves no audio.
- Audio with an added phrase such as "Sure, here it is" is marked as a mismatch.
- Covers AE2. A line needing 1.6x triggers a rewrite before any speed change.
- A rewritten line appears in the stage's list with both versions.
- A line that fails the first check and passes the second is kept without a mark. A line that fails twice is marked and is not voiced a third time.
- Covers AE4. Editing one line requests audio for that line only.
- A male speaker assigned a voice listed as female is refused before any paid call.
- A voice that the chosen engine does not offer is refused before any paid call.
