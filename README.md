# Subject2Object

[![DOI](https://zenodo.org/badge/1341009749.svg)](https://doi.org/10.5281/zenodo.22033640)
[![tests](https://github.com/drquandary/subject2object/actions/workflows/tests.yml/badge.svg)](https://github.com/drquandary/subject2object/actions/workflows/tests.yml)

**Computational-phenomenological extraction of experiential networks from first-person reports.**

Three language-model agents read short written reports of an experience — one agent
per experiential domain — and extract relational triples of the form
*(state, relation, state)*. Each report is read repeatedly, and only relations that
recur across independent readings survive a consistency filter. Surviving relations
are normalized onto theory-grounded relation families and assembled into directed
networks.

### What "agent" means here

Something narrower than the word usually implies in 2026. **Each agent is a single,
stateless model call with a fixed prompt** — no tool use, no memory, no planning loop,
no inter-agent communication. The three run independently and never see each other's
output.

They are called agents in the older multi-agent-systems sense: specialized workers
holding distinct competencies over shared input. The analogy the method actually leans
on is the *human coder* — three trained readers, each assigned one domain, whose output
is validated the way human coding is validated (Cohen's κ, d′, endorsement against
human raters).

If you came here for a tool-using agent framework, this is not one, and does not want
to be. The minimality is the design: because a single call is a weak instrument,
epistemic weight is carried by **repeated sampling plus human validation**, not by
model sophistication. That is what makes the result reproducible from a recorded
database with no model access at all.

Reference implementation for:

> Vadala, J. R. *Extracting the nature of first-person aesthetic experiences: A
> computational-phenomenological approach.*

The method was developed on museum-visitor responses to artwork, but nothing in the
pipeline is specific to that material: any corpus of short first-person reports works.

---

## Why repeated reading

A single pass from a language model is an interpretation, not a measurement. Reading
each report ten times and keeping only what recurs converts a one-shot interpretation
into a reproducible one, and makes the *instability* of the rest visible rather than
hidden. This is why the pipeline requires stochastic sampling: at `temperature: 0`
every run is identical, the consistency filter has nothing to measure, and the method
silently degrades into single-pass extraction. The extraction stage warns if you
configure it that way.

---

## Install

```bash
pip install -e ".[anthropic]"      # extraction against the Anthropic API
pip install -e ".[all,dev]"        # everything, including tests and plotting
```

Requires Python 3.10+.

## Try it with no data and no API key

```bash
python examples/synthetic_demo.py
```

Runs all six stages against a stub model in about a second.

## Run on your own reports

Your CSV needs one column of free text; one row per report.

```bash
export ANTHROPIC_API_KEY=sk-...
s2o run --input-csv data/my_responses.csv --output-dir output
```

Or with a config file:

```bash
s2o run --config config/quickstart.yaml
```

## Reproduce the published result

Given the study's database of recorded extractions, the whole pipeline re-runs
offline — no API key, no network, no cost:

```bash
s2o reproduce --db semantic_networks.db --output-dir output_reproduce
```

This is also the regression test. With `S2O_STUDY_DB` set, `pytest` asserts that
every network metric in the paper comes back exactly:

```bash
S2O_STUDY_DB=semantic_networks.db pytest
```

---

## The six stages

| # | Stage | What it does | Output |
|---|-------|--------------|--------|
| 1 | `ingest` | Load reports; detect and report the text column | `responses` table |
| 2 | `extract` | 3 agents x N reports x 10 runs | `runs`, `relationships` tables |
| 3 | `consistency` | Score every relation; retain composite >= 0.50 | `stable_triples_canonical.csv` |
| 4 | `normalize` | Map labels to relation families; lemmatize node labels | `stable_triples_normalized.csv` |
| 5 | `foils` | Build matched decoys for human validation | `validation_items.csv` |
| 5b | `validate` | d', odds ratios, kappa — *if* rater judgments exist | `validation_statistics.csv` |
| 6 | `networks` | Assemble directed graphs; compute reported metrics | `network_metrics.json` |

Each stage is a file-to-file transformation, so a run can be inspected, resumed, or
restarted from any point:

```bash
s2o status --config config/study.yaml     # what's done
s2o run --only networks                   # redo one stage
s2o run --through consistency             # stop early
s2o run --force                           # ignore existing outputs
```

Extraction resumes at the level of a single (report, run, domain) cell, so an
interrupted run costs nothing to restart.

### What the pipeline will not do

Stage 5b needs human raters. The pipeline generates the survey items and computes the
statistics once judgments come back, but it never simulates a judgment. If
`rater_judgments.csv` is absent the stage reports that it is waiting and the rest of
the pipeline continues.

---

## Scoring and thresholds

Each candidate relation is scored against **all** relations extracted for the same
report and domain, on four components:

- **node frequency** — how often its two nodes appear among all node slots
- **node Jaccard** — mean overlap of its node set against every other relation
- **edge Jaccard** — frequency of that exact triple
- **label agreement** — among relations over the same node pair, the share sharing its label

The composite is their unweighted mean. A relation is retained at **>= 0.50**: it
recurred in at least half of the independent runs. The threshold is a transparent
midpoint, not a tuned value; the full score distribution is written to
`all_relationship_consistency_scores.csv` so any other cutoff can be examined.

## Prompts are the instrument

The three domain prompts are reproduced verbatim from the published run and
checksummed at import:

```bash
s2o verify
```

If a prompt is edited, its hash changes, `manifest.json` records the difference, and
the run is no longer a reproduction of the paper. Editing is supported — silently
editing is not.

## Provenance

Every run writes `manifest.json`: resolved configuration and its fingerprint, prompt
checksums, per-stage status and outputs, and library versions. Two runs with the same
`config_fingerprint` used the same scientific parameters. Per-call metadata (model,
temperature, latency, tokens, errors) lands in the `call_log` table.

Scientific parameters are deliberately **not** environment-overridable — a threshold
that can change via a shell variable is a threshold that will not show up in a diff.

---

## Adapting to a new corpus

The domain set is not hard-coded to three. To study different domains, add prompts to
`agents/prompts.py` and relation families to `lookups.py`, then set
`extraction.domains`. Two things are worth keeping:

- **repeated reading with stochastic sampling** — the filter is the method
- **an explicit, reviewable relation vocabulary** — `lookups.RELATION_FAMILIES` is a
  research artifact, meant to be read and contested, not hidden in code

If extraction produces labels outside the lookup, the normalize stage fails loudly
and lists them. That is intentional: an unmapped label means the agents produced
vocabulary you have not reviewed yet.

## Using a different model

```yaml
extraction:
  provider: openai          # any OpenAI-compatible endpoint
  model: gpt-4o
  base_url: https://...     # optional
```

Results will differ from the paper; the manifest will show it.

## Layout

```
src/subject2object/
  agents/       prompts (checksummed), providers, the domain agent
  stages/       the six stages, each self-contained
  lookups.py    reviewed relation-family and lemma tables
  pipeline.py   orchestration, resume, manifest
  store.py      SQLite schema (identical to the published study's)
  cli.py        s2o
tests/          unit tests + end-to-end reproduction of published metrics
examples/       synthetic_demo.py — full pipeline, no API key
```

## Citation

```bibtex
@article{vadala_compphenom,
  author  = {Vadala, Jeffrey R.},
  title   = {Extracting the nature of first-person aesthetic experiences:
             A computational-phenomenological approach},
  year    = {2026}
}
```

## License

MIT — see `LICENSE`.
