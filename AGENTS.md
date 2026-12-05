# AGENTS.md

Every agent (Claude Code, Cowork, Codex, Hermes) reads this file before it does anything.
Confirm with this first line in your reply: "Read AGENTS.md (version <date>)."

AGENT-RULES START (version 2026-11-30)
These are stand-in rules. The agents-kit installer replaces everything between the
START and END lines with the current shared rules. Do not edit this block by hand.

1. Do not ask questions. If something is not clear, write your assumption and continue.
2. Do not stop until you have a deliverable result.
3. Use free tools and free tiers only. Do not spend money.
4. Skip any step that needs a key, a sign-in or a payment. List it under "Manual steps".
5. Never commit secrets. Keys go in .env (git ignored). List every key in .env.example.
6. Ask before you delete files, rewrite history or change anything you cannot undo.
7. Write the least code that works. Test each step before the next step.
8. Record each real choice (stack, service, data model) in DECISIONS.md.
9. Keep README.md and PROJECT_CONTEXT.md true when setup or commands change.
10. End with a plain recap: what works, what is left, Manual steps.
AGENT-RULES END

## Project notes

Put rules that are only for this project below this line. The installer keeps them.

- Read PROJECT_CONTEXT.md next, then PROGRESS.md, feature_list.json and DECISIONS.md.
- Run `./init.sh` before and after any change. It makes `.venv`, installs the project, lints, checks links and runs every test offline.
- Never type numbers into README.md or the docs blocks. Run `distillroute readme` to write them.
- Never train, tune or pick thresholds on the test split.
- Never edit a recorded fixture by hand.
- Docs use no em dashes, no dashes as punctuation and no semicolons. `tests/test_repo.py` checks it.

### Commands

| Job | Command |
| --- | --- |
| Setup, lint and test | `./init.sh` |
| Lint only | `.venv/bin/ruff check src tests scripts` and `.venv/bin/ruff format --check src tests scripts` |
| Test only | `.venv/bin/python -m pytest` |
| Build | `uv build` |
| Full benchmark | `.venv/bin/distillroute run` |
| Demo | `.venv/bin/distillroute demo` |
| Data hash check | `.venv/bin/distillroute hashes` |
| Write README tables and docs | `.venv/bin/distillroute readme` (add `--check` to verify) |
| Record teacher labels (needs a key) | `.venv/bin/distillroute record --provider groq` |

### Folder map

- `src/distillroute/`: the package. `teacher.py` is the label cache and record mode, `router.py` the threshold choice, `cli.py` the entry point.
- `tests/`: pytest suite. It runs offline. `tests/fixtures/` holds fake teacher answers.
- `data/`: BANKING77, the synthetic tickets, `SOURCES.json` and `prices.json`.
- `fixtures/teacher/<dataset>/<model>/`: recorded teacher answers by request hash.
- `results/`: the result files every README number comes from.
- `docs/`: generated page, guides and build notes.
- `scripts/`: link check, social preview and test fixture maker.
- `evals/cases.jsonl`: expected behaviour cases for the teacher and the router.
