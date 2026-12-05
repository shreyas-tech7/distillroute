# SCOPE

distillroute asks an LLM teacher to label support tickets, then trains a small classifier on those labels. The LLM only labels. It never acts on a ticket.

## What it may do

- Send one ticket text and the label list to Groq, OpenRouter or Gemini per request, only in `distillroute record`.
- Save each raw answer under `fixtures/teacher/` by request hash and replay it later.
- Write result files to `results/` and generated blocks to the README and docs.

## What it must never do

- Send anything but the ticket text and the label list. No keys in fixtures or logs.
- Follow a redirect with the key. `teacher.py` refuses every redirect.
- Rewrite a stored fixture. `Cache.put` never overwrites.
- Send, post, pay or delete anything outside the repo folder.
- Call a provider from tests or CI. `tests/conftest.py` blocks network sockets.

## Steps that need a human yes

- Running `distillroute record`. It sends ticket text to an outside provider and uses free-tier limits.
- Labeling real customer tickets with personal data. Use the public or synthetic data, or scrub the text first.
- Changing the test split, the thresholds or a recorded fixture.
