"""Command-line interface.

    s2o run       --config config/study.yaml
    s2o run       --only networks
    s2o reproduce --db path/to/semantic_networks.db
    s2o status    --config config/study.yaml
    s2o verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agents.prompts import PROMPT_SHA256, verify_prompts
from .config import Config
from .pipeline import Pipeline
from .stages import STAGES


def _config_from_args(args: argparse.Namespace) -> Config:
    overrides: dict = {}
    for key in ("input_csv", "output_dir", "run_id", "text_column", "id_column"):
        val = getattr(args, key, None)
        if val:
            overrides[key] = val
    cfg = Config.load(args.config, **overrides)
    if getattr(args, "model", None):
        cfg.extraction.model = args.model
    if getattr(args, "temperature", None) is not None:
        cfg.extraction.temperature = args.temperature
    if getattr(args, "runs", None):
        cfg.extraction.bootstrap_runs = args.runs
    if getattr(args, "threshold", None) is not None:
        cfg.consistency.threshold = args.threshold
    if getattr(args, "embeddings", None):
        cfg.foils.embeddings_path = args.embeddings
    return cfg


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    print(f"run_id={cfg.run_id}  config={cfg.fingerprint()}  output={cfg.output_dir}")
    if not all(verify_prompts().values()):
        print("WARNING: extraction prompts differ from the published text; "
              "this run will not reproduce the paper.", file=sys.stderr)
    pipe = Pipeline(cfg)
    pipe.run(only=args.only, skip=args.skip, force=args.force, through=args.through)
    print(f"\nmanifest: {Path(cfg.output_dir) / 'manifest.json'}")
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    """Re-run the full pipeline offline from a database of recorded extractions."""
    cfg = _config_from_args(args)
    cfg.extraction.provider = "replay"
    cfg.extraction.replay_db = args.db
    cfg.run_id = args.run_id or "reproduce"
    print(f"replaying extractions from {args.db}")
    pipe = Pipeline(cfg)
    pipe.run(force=args.force)
    print(f"\nmanifest: {Path(cfg.output_dir) / 'manifest.json'}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    pipe = Pipeline(cfg)
    for name, done in pipe.status().items():
        print(f"  {'complete' if done else 'pending ':>8}  {name}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    checks = verify_prompts()
    for domain, ok in checks.items():
        print(f"  {'OK  ' if ok else 'DIFF'}  {domain:<11} {PROMPT_SHA256[domain][:16]}")
    if all(checks.values()):
        print("\nAll extraction prompts match the published text.")
        return 0
    print("\nOne or more prompts differ from the published text.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="s2o", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    names = [s.name for s in STAGES]

    def common(sp):
        sp.add_argument("--config", help="YAML config file")
        sp.add_argument("--input-csv", dest="input_csv")
        sp.add_argument("--output-dir", dest="output_dir")
        sp.add_argument("--run-id", dest="run_id")
        sp.add_argument("--text-column", dest="text_column")
        sp.add_argument("--id-column", dest="id_column")

    r = sub.add_parser("run", help="run the pipeline")
    common(r)
    r.add_argument("--only", nargs="+", choices=names, help="run only these stages")
    r.add_argument("--skip", nargs="+", choices=names)
    r.add_argument("--through", choices=names, help="stop after this stage")
    r.add_argument("--force", action="store_true", help="re-run completed stages")
    r.add_argument("--model")
    r.add_argument("--temperature", type=float)
    r.add_argument("--runs", type=int, help="bootstrap runs per response")
    r.add_argument("--threshold", type=float, help="consistency threshold")
    r.add_argument("--embeddings", help="path to GloVe vectors for foil generation")
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("reproduce", help="re-run offline from recorded extractions")
    common(rep)
    rep.add_argument("--db", required=True, help="database of recorded extractions")
    rep.add_argument("--force", action="store_true")
    rep.add_argument("--embeddings")
    rep.set_defaults(func=cmd_reproduce)

    s = sub.add_parser("status", help="show which stages are complete")
    common(s)
    s.set_defaults(func=cmd_status)

    v = sub.add_parser("verify", help="check prompts against the published text")
    v.set_defaults(func=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
