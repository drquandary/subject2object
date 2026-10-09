# Method notes

How the implementation maps onto the paper, and the decisions a reader might
otherwise have to reverse-engineer from source.

## On the word "agent"

Each agent is one stateless call to one model with a fixed prompt. There is no tool
use, no memory across calls, no planning loop, and no communication between the three
agents; they run independently and never see each other's output. The supplement states
this directly: "Each agent is a single call to one model" (S3.1).

The term is used in two senses that predate the current tool-using one:

1. **Multi-agent systems** — independent specialized workers operating in parallel over
   shared input, outputs aggregated downstream.
2. **The human coder analogy** — and this is the one doing real work. Each agent
   occupies a role a trained human reader would otherwise occupy, and is validated
   exactly as human coding is: Cohen's kappa, d-prime, and endorsement rates against
   human raters on matched real-versus-foil items (S9).

The second sense is why the validation design is coherent rather than decorative. It is
also why the minimality is a feature: a single call is a weak instrument by
construction, so the epistemic weight sits in repeated sampling and human validation
rather than in model sophistication. The paper says as much — "The human-validation
step reported below, not any single model version, is what licenses our claims."

Anyone extending this should keep that asymmetry. Adding tool use or multi-step
reasoning to the extraction step would make each agent stronger and the *method* weaker,
because the consistency filter and the validation study are calibrated against a simple,
inspectable instrument.

## Stage-to-paper mapping

| Stage | Supplementary section | Published script this replaces |
|-------|----------------------|--------------------------------|
| ingest | S2 | (inline in `main.py`) |
| extract | S3 | `main.py`, `analyze_{emotional,sensory,conceptual}.py` |
| consistency | S6 | `recompute_consistency_v2.py` |
| normalize | S7 | `normalize_edge_labels.py`, `lemmatize_node_labels.py` |
| foils | S8 | `final_foil_generator.py` and variants |
| validate | S9 | `paper/validation_statistics.py` reproduces main Table 4 |
| networks | S10 | `01_network_analysis.py` |

## Two consistency scripts existed

The published repository contains two implementations. `compute_relationship_consistency.py`
scores a relation against the *runs* of its response — three components, run-level.
`recompute_consistency_v2.py` scores it against *all relations* in the response-domain
group — four components, including node frequency.

**The v2 four-component method is the published one.** It reproduces the
`rel_overall_consistency` column of `stable_triples_canonical.csv` exactly, and its
0.50 cutoff yields the published 320 triples. The three-component version yields a
different set. This framework implements v2, and `tests/test_reproduce_published.py`
pins it.

Anyone re-deriving the numbers from the repository should be aware of this, since the
file named `compute_relationship_consistency.py` reads like the primary one and is not.

## Deduplication

A relation that recurs across ten runs appears as ten rows. After thresholding, rows
are deduplicated per `(response_id, network_type, node_1, node_2)` — **directed**
pairs — keeping the highest-scoring instance. Confirmed against the published file:

- directed-pair dedup: 320 rows (matches)
- pair + label: 401
- undirected pair: 316

## Node lemmatization

The prompts asked for root forms ("keep emotion nodes in root forms"). Compliance was
incomplete: fourteen inflectional variant pairs survived into the stable set
(`curious`/`curiosity`, `colors`/`color`, and so on). They are merged onto canonical
forms before graph construction.

This merges *labels* only. No triple is lost. Distinct edges fall only where two
variants pointed at the same partner — three cases in the published data, all
emotional, e.g. `excited -> joy` and `excitement -> joy` becoming one edge.

`lookups.KEPT_DISTINCT_NOTES` records pairs that look mergeable and deliberately are
not.

## Degree conventions

Two different means are reported and they differ:

- `mean_degree_2E_over_N` — 2E/N over collapsed directed edges. **This is the paper's
  reported mean degree.**
- `mean_distinct_neighbours` — 2E/N over the undirected projection.

For the emotional network these are 2.25 and 2.16. Reporting the wrong one is the
easiest way to fail to reproduce a number that is otherwise correct.

"Collapsed" means one directed edge per node pair regardless of how many triples
produced it.

## What is deliberately not computed

Following the paper: no node-level centrality, no community detection. At this network
size (37-135 nodes, density below 0.02) those measures are unstable and sensitive to
algorithmic choices in ways that exceed the resolution of the data.

The bootstrap in `networks.py` resamples **responses**, not triples: the unit of
independence is the visitor.

## Temperature

The published extraction never passed a temperature, and requests went through a local
proxy that was not instrumented to log the outbound request body, so the effective
value is unrecoverable. The paper reports 1.0 as inferred, on the assumption the proxy
forwarded unmodified.

This framework requires the value explicitly and records it in the manifest. Evidence
that sampling was genuinely stochastic in the original run: 236 of 320 retained triples
(73.8%) had a node-frequency score below 1.0.

## Reproducing human validation

The optional pipeline validation stage provides exploratory summaries with
different estimators. Main Table 4 is reproduced from `validation_trials.csv`
by the separate paper script:

```bash
python -m pip install '.[paper]'
python paper/validation_statistics.py --trials ../data/validation_trials.csv --output table4.csv
```

The script uses pooled hit and false-alarm rates for overall d-prime, the
log-linear correction `(count + 0.5) / (trials + 1)` for per-rater d-prime and
two-tailed one-sample t tests, Wilson intervals over real-triple judgments,
logistic generalized estimating equations with an independence working
correlation and robust standard errors clustered by rater, and large-sample
analytic Cohen's kappa intervals. Kappa compares each Yes/No judgment with the
item's true real/foil status. Four sensory raters completed 29 trials; the
remaining raters completed 30. The CSV contains every formatted Table 4 cell.
The accompanying JSON preserves unrounded estimates and trial counts.

## Parse tolerance

Four output shapes occurred in the published run and all are accepted: a bare JSON
array, a single object, a fenced code block, and JSON with surrounding prose. Anything
else raises `ParseError` and is retried, so a parse failure can never be mistaken for
a genuine zero-relation result.

A record with null nodes is the prompt's documented signal for "no relation in this
passage". It yields zero triples and counts as a **successful** run. This is what
happened with the two responses in the published sample that produced no extractable
relations across all thirty runs — a point in the method's favour: the agents declined
to invent structure in one-clause reports rather than hallucinating it.
