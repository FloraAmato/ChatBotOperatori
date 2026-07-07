"""CLI di ingestion:  python -m docmentor.ingestion.cli [--force]"""

from __future__ import annotations

import argparse

from .indexer import ingest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Indicizza i manuali (PDF/XML).")
    parser.add_argument("--force", action="store_true",
                        help="re-indicizza tutto, anche i file invariati")
    args = parser.parse_args(argv)

    def progress(name: str, i: int, n: int) -> None:
        print(f"  [{i}/{n}] {name}", flush=True)

    report = ingest(force=args.force, progress=progress)
    print(report.summary())


if __name__ == "__main__":
    main()
