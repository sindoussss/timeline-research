import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from lab import FOCUS


ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8765/"


def available():
    try:
        with urlopen(URL + "api/state", timeout=2) as response:
            result = json.load(response)
            return isinstance(result, dict) and result.get("focus") == FOCUS and "report" in result
    except (OSError, ValueError, URLError):
        return False


def main():
    if available():
        webbrowser.open(URL)
        return 0
    workspace = ROOT.parent.parent
    data = workspace / "work" / "lab-runtime" if ROOT.parent.name == "outputs" else ROOT / "state"
    data.mkdir(parents=True, exist_ok=True)
    with (data / "server.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-B", "-u", str(ROOT / "lab.py"), "--data-dir", str(data)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    for _ in range(20):
        if available():
            webbrowser.open(URL)
            return 0
        if process.poll() is not None:
            break
        time.sleep(0.4)
    print(f"TimeLine did not answer. See {data / 'server.log'} for details.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
