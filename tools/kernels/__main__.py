# SPDX-License-Identifier: Apache-2.0
"""Run with python -m tools.kernels from the root of the mono checkout."""

import argparse
import json

from .routes import MODEL, OP, case_id, explain, mxfp8, parse_case


def rows(value):
    first, sep, last = value.partition(":")
    lo, hi = int(first), int(last) if sep else int(first)
    if lo <= 0 or hi < lo:
        raise argparse.ArgumentTypeError("Use a positive M or inclusive M:M range")
    return range(lo, hi + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    ls = commands.add_parser("list")
    ls.add_argument("model", choices=[MODEL])
    ls.add_argument("--op", choices=[OP], default=OP)
    for action in ("explain", "check", "bench", "tune"):
        cmd = commands.add_parser(action)
        cmd.add_argument("case_id", type=parse_case)
        cmd.add_argument("--m", type=rows, required=True)
        if action == "explain":
            cmd.add_argument("--padded-m", type=int)
        else:
            cmd.add_argument(
                "--candidate",
                choices=["served", "row_major"],
                default="row_major" if action == "tune" else "served",
            )
            if action in ("bench", "tune"):
                cmd.add_argument("--against", choices=["served"], default="served")
                cmd.add_argument("--rounds", type=int, default=6)
                cmd.add_argument("--replays", type=int, default=80)
                cmd.add_argument(
                    "--weights",
                    choices=("warm", "rotating"),
                    default="warm",
                    help="Reuse one packed weight or rotate through at least 512 MiB on gfx950",
                )
    args = parser.parse_args()
    if args.action == "list":
        for key in sorted(mxfp8.ROUTES):
            print(case_id(key))
        return
    for m in args.m:
        if args.action == "explain":
            report = explain(args.case_id, m, args.padded_m)
        else:
            from .bench import recommendation, run

            report = run(
                args.case_id,
                m,
                args.candidate,
                rounds=getattr(args, "rounds", None),
                replays=getattr(args, "replays", None),
                weights=getattr(args, "weights", "warm"),
            )
            if args.action in ("bench", "tune"):
                report["against"] = args.against
            if args.action == "tune":
                report["next"] = recommendation(report)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
