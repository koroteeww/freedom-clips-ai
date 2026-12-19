# 006 Three-Language Proof - Specification

**Depends on:** 002, 003, 004

## User story

As the film's owner, I want the same three minutes in German, Hindi and English, so that I can decide by ear whether to dub the whole film.

## Success criteria

- Every line in the reviewed `lines.json` is present in each of the three languages, and that file covers all speech of July lines 403-427.
- Median difference between a dubbed line's start and the original spoken start is at most 0.3 s, and no line is more than 1.0 s late.
- The letters in the test part are voiced correctly: Pavel Tretyakov's by a male voice, Vera's by a female voice.
- Integrated loudness of each dub is within 1 LU of the source part, with true peak at or below -1 dBTP.
- Ivan accepts the English and German by ear. A Hindi speaker checks the Hindi before it is published.

## Clarifications

- **One language fails a criterion.** The miss is listed with its line and cause, and the other languages still finish.
- **The spending limit is reached.** The run stops, keeps its results and reports what is left.

## Accepted when

- Success Criteria are met, or each miss is listed with its line and cause.
