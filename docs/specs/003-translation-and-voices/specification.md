# 003 Translation and Voices - Specification

**Depends on:** 001, 002

## User story

As the person making a dub, I want a translation that fits the time and voices I have chosen by ear, so that the speech sounds natural in each language.

## Requirements

- R5. Each speaker keeps one voice for the whole dub, and that voice matches the speaker's male or female label.
- R7. The target language is a parameter; English, Hindi and German are the tested languages, with Hindi and German first in priority.
- R8. Translation receives the speaker's male/female label, the neighbouring lines, a glossary and the time available.
- R9. A line that is too long is rewritten shorter before its speech is sped up.
- R11. Every voiced line is transcribed back and compared with its script, a mismatched line is voiced once more automatically, and remaining mismatches are listed for listening.

## Acceptance examples

- AE1. **Covers R4, R5, R8.** Given the husband's and the wife's letters in the test part, when the Hindi dub is made, then his lines use a male voice with masculine first-person verb forms and hers use a female voice with feminine forms.
- AE2. **Covers R9, R10.** Given a German line that needs 1.6x speed, when it is fitted, then a shorter translation is requested and voiced before any speed change.
- AE4. **Covers R16.** Given a finished German run, when one translated line is edited and the run repeats, then only that line is voiced again.

## Clarifications

- **The reply misses a line.** Only that line is requested again.
- **The reply is cut off.** It counts toward the token-limit stop, and no second request is sent for it.
- **The voice adds or changes words.** The line is voiced once more, then marked for listening.
- **A shortened line changes the meaning.** Every shortened line is shown beside the approved text before rendering.
- **The chosen voice does not exist or does not match the speaker.** The run stops before any paid call.

## Accepted when

- Ivan can read and edit each language's translation beside the Russian text.
- The audition table and samples exist for all three languages, and its cost is recorded.
