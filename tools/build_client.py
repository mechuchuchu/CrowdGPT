"""Refresh the inline codecs shipped to clients with the three-file updater."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client.py"
MODULES = ("crowdgpt_client/codecs/engram.py", "crowdgpt_client/codecs/ngd1.py")
BODY = "# Inline in client.py below this line.\n"


def render(source):
    for path in MODULES:
        module = (ROOT / path).read_text(encoding="utf-8")
        start = f"# BEGIN GENERATED {path}\n"
        end = f"# END GENERATED {path}\n"
        if module.count(BODY) != 1 or source.count(start) != 1 or source.count(end) != 1:
            raise ValueError(f"Missing or duplicate build marker for {path}")
        left = source.index(start) + len(start)
        right = source.index(end, left)
        source = source[:left] + module.split(BODY)[1].strip() + "\n" + source[right:]
    compile(source, str(CLIENT), "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if regeneration is needed")
    args = parser.parse_args()
    original = CLIENT.read_text(encoding="utf-8")
    updated = render(original)
    if original != updated:
        if args.check:
            raise SystemExit("Stale inline codecs. Run python tools/build_client.py")
        CLIENT.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
