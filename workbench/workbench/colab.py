"""Running the workbench inside Google Colab, with its library kept on Google Drive.

The library is worked on from Colab's local disk (SQLite doesn't like Drive's network folder) and
copied to Drive every few minutes and whenever save() is called. start() brings the last copy back.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

LOCAL = Path("/content/workbench-home")
DRIVE = Path("/content/drive/MyDrive/workbench")
_state: dict = {}


def start(port: int = 8765, drive: Path | str | None = DRIVE, every_minutes: float = 5) -> str:
    """Start the app on this Colab machine and show a link to it. Returns the link."""
    drive = Path(drive) if drive else None
    if drive:
        from google.colab import drive as gdrive

        if not Path("/content/drive/MyDrive").exists():
            gdrive.mount("/content/drive")
        drive.mkdir(parents=True, exist_ok=True)
        if (drive / "workbench.db").exists() and not (LOCAL / "workbench.db").exists():
            print(f"Bringing back your library from {drive} ...")
            shutil.copytree(drive, LOCAL, dirs_exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)

    proc = _state.get("proc")
    if proc is None or proc.poll() is not None:
        log = open(LOCAL / "server.log", "a")
        proc = subprocess.Popen([sys.executable, "-m", "workbench.cli", "serve", "--home", str(LOCAL), "--port", str(port)],
                                stdout=log, stderr=subprocess.STDOUT)
        _state["proc"] = proc
        for _ in range(240):
            try:
                httpx.get(f"http://127.0.0.1:{port}/api/blocks", timeout=2)
                break
            except httpx.HTTPError:
                if proc.poll() is not None:
                    raise RuntimeError(f"The app stopped while starting. See {LOCAL / 'server.log'}.")
                time.sleep(0.5)

    if drive and "saver" not in _state:
        _state["drive"] = drive

        def loop():
            while True:
                time.sleep(every_minutes * 60)
                try:
                    save(quiet=True)
                except Exception as e:  # keep saving on later rounds
                    print(f"Saving to Drive failed this time: {e}")

        _state["saver"] = threading.Thread(target=loop, daemon=True)
        _state["saver"].start()

    from google.colab.output import eval_js, serve_kernel_port_as_window

    url = eval_js(f"google.colab.kernel.proxyPort({port})")
    serve_kernel_port_as_window(port, anchor_text="Open the workbench")
    print(f"\nThe workbench is running. The link only works for your Google account, and while this notebook is connected.")
    if drive:
        print(f"Your library is copied to {drive} every {every_minutes:g} minutes. Run workbench.colab.save() before you stop.")
    return url


def save(quiet: bool = False) -> None:
    """Copy the library to Google Drive now."""
    drive = _state.get("drive") or DRIVE
    if not (LOCAL / "workbench.db").exists():
        return
    drive.mkdir(parents=True, exist_ok=True)
    # A consistent copy of the database even while the app is writing to it.
    src = sqlite3.connect(LOCAL / "workbench.db")
    dst = sqlite3.connect(drive / "workbench.db.tmp")
    src.backup(dst)
    dst.close()
    src.close()
    (drive / "workbench.db.tmp").replace(drive / "workbench.db")
    for folder in ("blocks", "runs"):
        if (LOCAL / folder).exists():
            subprocess.run(["rsync", "-a", "--exclude", ".cache", f"{LOCAL / folder}/", f"{drive / folder}/"], check=True)
    if not quiet:
        print(f"Saved to {drive}.")


def stop() -> None:
    """Save, then stop the app."""
    save()
    proc = _state.pop("proc", None)
    if proc and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=20)
    print("Stopped.")
