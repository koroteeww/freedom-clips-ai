# 005 WebRTC Preview - Tasks

Tasks run in this order. Each ends in one commit with its tests.

- T024. Bring in the server and page with the shared key reader; add Hindi and German
- T025. Return the result from disk; tests with a fake OpenAI endpoint

## Tests for T024 to T025

- With no key set, the session request returns an error that names the variable and contains no key.
- A Hindi request sends `hi` to a fake OpenAI endpoint.
- An unsupported language is refused before any outside request.
- The server listens only on `127.0.0.1`.
