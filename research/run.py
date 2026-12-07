"""Run a checkout-local research tool with access to the shared project scripts."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research/scripts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="script name without .py, such as evaluate_campaign")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments forwarded to the tool")
    options = parser.parse_args()
    available = {path.stem: path for path in TOOLS.glob("*.py")
                 if 'if __name__ == "__main__":' in path.read_text(encoding="utf-8")}
    if options.tool not in available:
        parser.error(f"choose a research tool: {', '.join(sorted(available))}")
    sys.path[:0] = [str(TOOLS), str(ROOT / "scripts")]
    sys.argv[1:] = options.args
    runpy.run_path(str(available[options.tool]), run_name="__main__")


if __name__ == "__main__":
    main()
