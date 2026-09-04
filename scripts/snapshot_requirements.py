"""Capture Vaxim's installed dependency closure for this Python/platform.

Run after installing the runtime and development requirements. This records
versions, not download hashes; retain research inputs and seeds separately.
"""
from __future__ import annotations

import argparse
from importlib.metadata import distribution
from pathlib import Path
import platform
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    pending = [Requirement(line) for line in (root / "requirements.txt").read_text().splitlines()
               if line.strip() and not line.startswith("#")]
    pending += [Requirement(line) for line in project["project"]["optional-dependencies"]["dev"]]
    pending += [Requirement(line) for line in project["build-system"]["requires"]]
    pending += [Requirement("pip")]
    pins, seen = {}, set()
    while pending:
        requirement = pending.pop()
        name = canonicalize_name(requirement.name)
        installed = distribution(name)
        if installed.version not in requirement.specifier:
            raise RuntimeError(f"{name} {installed.version} does not satisfy {requirement}")
        pins[name] = installed.version
        extras = {"", *requirement.extras}
        for extra in extras:
            if (name, extra) in seen:
                continue
            seen.add((name, extra))
            for text in installed.requires or []:
                child = Requirement(text)
                if child.marker is None or child.marker.evaluate({"extra": extra}):
                    pending.append(child)
    header = (f"# Installed Vaxim runtime, dev, and build dependency closure.\n"
              f"# {platform.system()} {platform.machine()}, Python {sys.version.split()[0]}.\n"
              "# Regenerate with scripts/snapshot_requirements.py after intentional dependency updates.\n"
              "# Exact versions; not a cross-platform or hash-locked resolver output.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(header + "".join(f"{name}=={version}\n" for name, version in sorted(pins.items())), encoding="utf-8")
    print(f"Wrote {len(pins)} pinned dependencies to {args.output}")


if __name__ == "__main__":
    main()
