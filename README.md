# AI Ticket Triage Pipeline

This repo contains a small replayable support-ticket triage pipeline, a local dashboard, fixtures, feedback memory, validation, and tests.

## Layout

```text
.
├── main.py                 # Pipeline CLI
├── validate.py             # Artifact validation CLI
├── feedback.py             # Append human feedback corrections
├── tickets.json            # Default input tickets
├── label_schema.json       # Default label schema
├── triage/                 # Pipeline implementation
├── dashboard/              # Local operator dashboard
├── fixtures/               # Extra and stress-test ticket sets
├── feedback_data/          # Operator feedback JSONL
├── outputs/                # Generated pipeline artifacts
└── tests/                  # Unit tests
```

## Run

Default run writes the required artifacts at the repo root:

```bash
python3 main.py
python3 validate.py
```

For organized local runs, pass an output directory:

```bash
python3 main.py --out outputs/current
python3 validate.py --out outputs/current
```

Run a fixture:

```bash
python3 main.py --tickets fixtures/tickets_weird.json --out outputs/weird/run
python3 validate.py --tickets fixtures/tickets_weird.json --out outputs/weird/run
```

Run with feedback memory:

```bash
python3 main.py \
  --tickets fixtures/tickets_feedback_demo.json \
  --feedback fixtures/feedback_sample.jsonl \
  --out outputs/feedback-applied/run
```

For assignment-style root artifacts, pass `--out .`.

## Dashboard

```bash
python3 dashboard/server.py
```

Then open:

```text
http://127.0.0.1:8765
```

The dashboard can rerun the pipeline, validate artifacts, inspect raw model outputs, and save feedback corrections.

## Tests

```bash
python3 -m unittest discover -s tests
```
