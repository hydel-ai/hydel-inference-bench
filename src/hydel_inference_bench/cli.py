"""Command-line entry point for hydel-inference-bench.

  hydel-inference-bench plan [matrix options]          print the request matrix and token budget, send nothing
  hydel-inference-bench run [options] --out DIR        run the matrix against an endpoint
  hydel-inference-bench compare A.json B.json          side-by-side Markdown comparison of two results.json files
  hydel-inference-bench dry-run [--out DIR]            full end-to-end check against the local mock server (no spend)
  hydel-inference-bench mock [--port 8765]             serve the local mock endpoint
  hydel-inference-bench --dry-run [--out DIR]          same as the dry-run subcommand
  hydel-inference-bench --version
"""

from __future__ import annotations

import sys

from . import __version__

USAGE = __doc__


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE.strip())
        print()
        print("Run 'hydel-inference-bench <command> --help' for the options of one command.")
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"hydel-inference-bench {__version__}")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in ("--dry-run", "dry-run"):
        import argparse

        from . import dry_run

        ap = argparse.ArgumentParser(prog="hydel-inference-bench dry-run", description="Run every scenario against the local mock server. No network, no spend.")
        ap.add_argument("--out", default=None, help="output directory (default: ./hydel_inference_bench_dry_run)")
        a = ap.parse_args(rest)
        return dry_run.main(a.out)
    if cmd in ("plan", "run"):
        from . import bench

        return bench.main([cmd, *rest])
    if cmd == "compare":
        from . import compare

        old = sys.argv
        try:
            sys.argv = ["hydel-inference-bench compare", *rest]
            return compare.main()
        finally:
            sys.argv = old
    if cmd == "mock":
        from . import mock_server

        old = sys.argv
        try:
            sys.argv = ["hydel-inference-bench mock", *rest]
            mock_server.main()
        finally:
            sys.argv = old
        return 0
    print(f"hydel-inference-bench: unknown command {cmd!r}\n", file=sys.stderr)
    print(USAGE.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
