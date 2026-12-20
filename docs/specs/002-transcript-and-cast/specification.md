# 002 Transcript and Cast - Specification

**Depends on:** 001

## User story

As the person making a dub, I want every line to carry its real spoken time, its speaker and a male or female label, so that the dub is in time and uses the right voice.

## Requirements

- R2. Every line's start and end come from word times heard in the audio, never from text length.
- R3. Lines are whole sentences or whole thoughts and never begin mid-sentence. A sentence cut by the edge of the requested part is left undubbed and named in the report.
- R4. Every line has a speaker, every speaker has a male, female or unknown voice label, and uncertain cases are marked for review.
- R6. Speaker and male/female detection works without any model that closes on or before 2027-02-26.

## Acceptance examples

- AE5. **Covers R4.** Given a line with too little voiced sound to measure pitch, when the cast file is written, then it keeps its speaker's label and is marked for review.

## Clarifications

- **The part starts or ends inside a sentence.** That fragment is marked, left undubbed and reported.
- **A word was misheard.** The text can be corrected and the measured times stay.
- **A line is too quiet or short to measure pitch.** It keeps its speaker's label and is marked.
- **Two people share a line.** The one who speaks longer gets it, and it is marked.
- **There is no speech.** The transcript is empty and a message says so.
- **Two women sound alike.** Pitch cannot separate them, so voices are also compared by a local model, and the cast is reviewed before translation.
- **The service gives one person several names.** Voices that sound the same get one name through the whole film.

## Accepted when

- In the test part every line start is within 0.3 s of a manual check by ear on at least five lines.
- Speech in the time ranges of July's eight Pavel lines is labelled male, and all other speech in the test part is labelled female.
