"""Verify and install the release's trajectory data from a downloaded ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    manifest = json.loads(
        (ROOT / "report/data-assets.json").read_text(encoding="utf-8")
    )
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != manifest["sha256"]:
        parser.error("the ZIP SHA-256 does not match the recorded release")
    with zipfile.ZipFile(args.archive) as z:
        if set(z.namelist()) != set(manifest["files"]):
            parser.error("the ZIP contents do not match the release manifest")
        for name, digest in manifest["files"].items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                parser.error(f"file SHA-256 mismatch for {name}")
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"Installed {len(manifest['files'])} verified trajectory files")


if __name__ == "__main__":
    main()
