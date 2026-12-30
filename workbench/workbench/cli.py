"""Command line: `workbench serve` starts the app on this computer."""

from __future__ import annotations

import argparse
import os
import webbrowser
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="workbench")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="Start the app")
    serve.add_argument("--host", default="127.0.0.1", help="Only this computer can reach it by default")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--home", type=Path, default=None, help="Where blocks and runs are kept (default ~/.workbench)")
    serve.add_argument("--open", action="store_true", help="Open the app in a browser")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        from .server import create_app

        url = f"http://{args.host}:{args.port}"
        if args.home:
            os.environ["WORKBENCH_HOME"] = str(args.home)
        app = create_app(args.home, server_url=url)
        from .server import WEB_DIST

        print(f"Workbench is running at {url}  (library in {app.state.store.home})")
        if not WEB_DIST.exists():
            print("The web app isn't built yet, so only the API is available. Build it with:\n"
                  "  cd web && npm install && npm run build")
        if args.open:
            webbrowser.open(url)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
