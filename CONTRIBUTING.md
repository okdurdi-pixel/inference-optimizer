# Contributing to Batchline

Thanks for looking. This is a small, dependency-free Python project; the bar
for changes is that they stay that way unless there is a strong reason.

## Setup

No installs are required for the core, tests, or demo:

```bash
python3 -m unittest discover -s tests -v
python3 demo.py
```

Optional: `pip install ruff` for linting (`make lint`).

## Ground rules

- **Truthfulness first.** Simulated/mocked behaviour must be labelled as such
  in code, docs, and output. No invented metrics; benchmark numbers must come
  from a run you can reproduce, with the command included.
- **Stdlib-first.** New runtime dependencies need a justification in the PR
  description and an ADR in `docs/DECISIONS.md` if they change the design.
- **Tests with behaviour.** Every new behaviour gets a test, including at
  least one edge or failure case. The suite must pass on Python 3.10-3.12.
- **No secrets.** Real provider keys are env-gated only (see `.env.example`)
  and must never be committed.

## Pull requests

Keep them focused: one change, a clear description of the trade-off, and the
test output. Design-level changes should update `docs/ARCHITECTURE.md` and
add an ADR rather than silently diverging from them.
