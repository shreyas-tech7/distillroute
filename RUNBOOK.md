# RUNBOOK

distillroute is a command line tool. It has no server, no database and no live URL.

## Start

1. Install Python 3.11 or newer. `uv` is optional and faster.
2. Run `./init.sh`. It makes `.venv`, installs the project, lints, checks links and runs every test offline.
3. Run `.venv/bin/distillroute demo` for a short tour.
4. Run `.venv/bin/distillroute run` and then `.venv/bin/distillroute readme` to refresh results and the README tables.

## Stop

Nothing keeps running. Press Ctrl+C to stop a long run. A stopped `record` run keeps every answer it saved, and the next run reuses them.

## Deploy

There is nothing to deploy. A merge to `main` runs CI. A release is a git tag that the owner makes on GitHub.

## Roll back

1. Find the merge commit on `main`.
2. On GitHub, open the pull request and press Revert. Or run `git revert -m 1 <merge-sha>` on a new branch and open a pull request.
3. Wait for CI to pass, then merge.

## Check health

- `./init.sh` prints `init.sh: all checks passed`.
- `.venv/bin/distillroute readme --check` exits 0.
- `.venv/bin/distillroute hashes` prints `ok` for every data file.
- The CI badge on the README is green.

## Rotate a key (owner steps)

The keys are used only by `distillroute record`.

1. Make a new key in the Groq, OpenRouter or Gemini dashboard.
2. Put it in your local `.env` as `GROQ_API_KEY`, `OPENROUTER_API_KEY` or `GEMINI_API_KEY`.
3. If a workflow uses it, update the GitHub Actions secret with the same name.
4. Delete the old key in the provider dashboard.

## Common errors

| Error | Cause | Fix |
| --- | --- | --- |
| `"result": "blocked"` with `... is not set` | The key is not set | Set it in `.env` or the shell |
| `"result": "blocked"` with `answered HTTP 401` | The key is wrong or expired | Rotate the key as above |
| `KeyError: no recorded teacher label ...` | Replay asked for a request that was never recorded | Run `distillroute record` with the same seed and budgets |
| `readme --check` fails in CI | Results changed but generated blocks did not | Run `distillroute readme` and commit the result |
| `test_writing_rules` fails | A doc has a semicolon, an em dash or a banned phrase | Rewrite the sentence |
