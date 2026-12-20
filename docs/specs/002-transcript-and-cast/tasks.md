# 002 Transcript and Cast - Tasks

Tasks run in this order. Each ends in one commit with its tests.

- T006. Word times from local Whisper, with a failing test for the old timing error first
- T007. Lines from sentences and pauses; edge fragments; corrected transcripts keep times
- T008. Old transcription script takes its line times from the shared module
- T009. Pitch measurement and male/female decision per speaker
- T010. Speaker labels through OpenRouter, mapped to lines
- T011. Import of existing speaker labels with a time offset
- T030. One name per person, by comparing voices

## Tests for T030

- One person under two labels becomes one speaker; two people under one label are told apart.
- A very short line follows its label, and a voice unlike all others is marked.

## Tests for T006 to T008

- Two sentences separated by a 5 s pause give a second line that starts after the pause.
- A part that starts inside a sentence marks that fragment and does not translate or voice it.
- A correction that fixes one name keeps the line's original times.
- A corrected word with no heard match takes its time from its neighbours, and the line is marked if that word begins or ends it.
- A real sentence containing «расшифровка» is not removed as a subtitle credit.
- Silent audio gives an empty transcript and a clear message.

## Tests for T009 to T011

- Generated tones at 85 Hz and 200 Hz are labelled male and female.
- Covers AE5. A line with almost no voiced frames keeps its speaker's label and is marked for review.
- A speaker with nine lines near 200 Hz and one near 85 Hz stays female, and the odd line is marked.
- A line covering two speakers takes the one with more speaking time and is marked.
- Labels imported with a 132.12 s offset land on the right lines even when the old times are 8 s wrong, and no paid call is made.
- A manual label in `cast.json` survives a repeated run.
