"""Command-line entry point: `pmpe <group> <command>`.

    pmpe collect kalshi [--domains ...] [--max-minutes N]   settled Kalshi markets and price history (read-only)
    pmpe collect macro                                      public macro files with provenance records
    pmpe collect polymarket [--events] [--prices] [--check-prices N]
                                                            Polymarket macro events and prices (read-only)
    pmpe study recession|earnings|macro|info|synthetic [--validate] [--reps N]
    pmpe study venues [--dry-run | --ledger]                Kalshi vs Polymarket on the same propositions
    pmpe live forecast|resolve|verify|anchor|summary [--series ...] [--max-days N] [--dry-run]
    pmpe export web|platform                                terminal data bundle / platform metadata
    pmpe serve [--port 8823]                                FastAPI service (needs the [api] extra)
    pmpe ingest-evidence <dir> [--offline] [--max-age-hours 24] [--rho 1]
                                                            research briefs -> evidence ledger (data/evidence/)
    pmpe daemon [--mode dry-run|semi|auto] [--interval-seconds 300] [--once] [--live-confirm]
                                                            poll briefs, risk-check, execute, reconcile ([exec] extra)
    pmpe reconcile [--paper]                                sync orders, fills and P&L into the execution log
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    group, rest = argv[0], argv[1:]
    if group == "collect":
        what = rest[0] if rest else "kalshi"
        if what == "kalshi":
            from .data.kalshi_collect import main as collect
            collect(rest[1:])
        elif what == "macro":
            from .data.sources import fetch_all
            print(json.dumps(fetch_all(), indent=1))
        elif what == "polymarket":
            from .data.polymarket_collect import main as collect_polymarket
            collect_polymarket(rest[1:])
        else:
            raise SystemExit(f"unknown collect target {what}")
    elif group == "study" and rest[:1] == ["venues"]:
        from .research import venues
        venues.main(rest[1:])
    elif group == "study":
        ap = argparse.ArgumentParser(prog="pmpe study")
        ap.add_argument("name", choices=["recession", "earnings", "macro", "info", "synthetic"])
        ap.add_argument("--validate", action="store_true")
        ap.add_argument("--reps", type=int, default=50)
        ap.add_argument("--workers", type=int, default=4)
        a = ap.parse_args(rest)
        if a.name == "recession":
            from .research import recession
            print(recession.run()["scores"].to_string())
        elif a.name == "earnings":
            from .research import earnings
            print(earnings.run(validation=a.validate)["scores"].to_string())
        elif a.name == "macro":
            from .research import macro_markets
            if a.validate:
                print(json.dumps(macro_markets.run(write=False, validate_only=True)["diagnostics"], indent=1, default=str))
            else:
                print(macro_markets.run()["scores"].to_string())
        elif a.name == "info":
            from .research import market_info
            print(market_info.run()["table"].round(3).to_string())
        else:
            from .research import synthetic
            print(json.dumps(synthetic.main(a.reps, a.workers), indent=1, default=str))
    elif group == "live":
        from .live import main as live
        live(rest)
    elif group == "export":
        what = rest[0] if rest else "web"
        if what == "web":
            from .export.web import main as export_web
            export_web()
        elif what == "platform":
            from .export.platform import main as export_platform
            export_platform()
        else:
            raise SystemExit(f"unknown export target {what}")
    elif group == "serve":
        ap = argparse.ArgumentParser(prog="pmpe serve")
        ap.add_argument("--port", type=int, default=8823)
        ap.add_argument("--host", default="127.0.0.1")
        a = ap.parse_args(rest)
        import uvicorn
        uvicorn.run("pmpe.api.app:app", host=a.host, port=a.port)
    elif group == "ingest-evidence":
        from .evidence.ingest import main as ingest_evidence
        return ingest_evidence(rest)
    elif group == "daemon":
        from .execution.daemon import main as daemon
        return daemon(rest)
    elif group == "reconcile":
        from .execution.daemon import reconcile_main
        return reconcile_main(rest)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
