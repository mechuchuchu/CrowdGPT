"""Refresh the inline modules shipped to clients with the three-file updater."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client.py"
PROBE = "crowdgpt_client/hardware/probe.py"
MODULES = (
    "crowdgpt_client/codecs/engram.py",
    "crowdgpt_client/codecs/ngd1.py",
    "crowdgpt_client/hardware/devices.py",
    "crowdgpt_client/hardware/placement.py",
    "crowdgpt_client/task_meta.py",
    "crowdgpt_client/model.py",
    "crowdgpt_client/optimizers.py",
    "crowdgpt_client/checkpoint.py",
    "crowdgpt_client/dataset.py",
    "crowdgpt_client/transport/retry.py",
    "crowdgpt_client/transport/download.py",
    "crowdgpt_client/transport/cache.py",
    "crowdgpt_client/transport/upload.py",
    "crowdgpt_client/transport/lifecycle.py",
    PROBE,
)
BODY = "# Inline in client.py below this line.\n"


def render(source):
    for path in MODULES:
        module = (ROOT / path).read_text(encoding="utf-8")
        compile(module, path, "exec")
        if path == PROBE:
            # The isolated child runs this script with python -c. It cannot import the package.
            body = '_HW_PROBE_SRC = r"""\n' + module + '"""'
        else:
            if module.count(BODY) != 1:
                raise ValueError(f"Missing or duplicate inline marker in {path}")
            body = module.split(BODY)[1].strip()
        start = f"# BEGIN GENERATED {path}\n"
        end = f"# END GENERATED {path}\n"
        if source.count(start) != 1 or source.count(end) != 1:
            raise ValueError(f"Missing or duplicate build marker for {path}")
        left = source.index(start) + len(start)
        right = source.index(end, left)
        source = source[:left] + body + "\n" + source[right:]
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
            raise SystemExit("Stale inline modules. Run python tools/build_client.py")
        CLIENT.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
