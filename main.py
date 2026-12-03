from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from app.config import load_settings
from app.pricing_engine import ActuarialPricingModel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Insurance Actuarial Pricing & Risk Engine v1.0")
    sub = parser.add_subparsers(dest="cmd")

    eval_p = sub.add_parser("evaluate", help="Run 5-fold CV RMSLE training on insurance CSV dataset")
    eval_p.add_argument("--csv", default="./datasets/insurance_policies.csv")

    sub.add_parser("serve", help="Run FastAPI Insurance Underwriting Workbench")
    args = parser.parse_args(argv)

    if args.cmd == "evaluate":
        model = ActuarialPricingModel(args.csv)
        model.load_and_train()
        sys.stdout.write(json.dumps({"metrics": model.metrics, "tiers": model.tier_benchmarks}, indent=2) + "\n")
        return 0

    cfg = load_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, log_level=cfg.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
