"""Verify the installed wheels' dependency pins and dist-info notice inventory."""
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import re
import sys

LOCK = Path(__file__).resolve().parents[1] / "locks"
PIN = LOCK / "macos-arm64-cp311.txt"
MAIN = LOCK / "m1-licenses.json"
FILES = LOCK / "notices.sha256"


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def inventory(records):
    pins = {}
    for spec in PIN.read_text().replace("\\\n", " ").splitlines():
        if not spec.strip() or spec.lstrip().startswith("#"):
            continue
        name, version = spec.split()[0].split("==")
        key = canonical(name)
        require(key not in pins and re.search(r"--hash=sha256:[a-f0-9]{64}\b", spec),
                "duplicate or unhashed pin " + key)
        pins[key] = version
    require(len(records) == len(pins) and {canonical(r["package"]) for r in records} == set(pins),
            "missing or extra package entry")
    checksums = {}
    for record in records:
        name, version = record["package"], record["version"]
        dist = metadata.distribution(name)
        require(pins[canonical(name)] == dist.version == version, "wrong version " + name)
        require(canonical(name) == canonical(dist.metadata["Name"]), "wrong distribution " + name)
        require(record["source"] == f"https://pypi.org/project/{name}/{version}/", "wrong URL " + name)
        declared = dist.metadata.get("License-Expression")
        require(record["declared_or_main_license"] and (not declared or
                declared == record["declared_or_main_license"]), "review license metadata for " + name)
        files = {}
        for path in dist.files or []:
            parts = path.parts
            inside = any(n.endswith(".dist-info") for n in parts)
            if (inside and "licenses" in parts) or re.search(
                    r"^(licen[sc]e|copying|notice|copyright|authors)([-_.]|$)", path.name, re.I):
                files[str(path)] = sha256(path.locate().read_bytes()).hexdigest()
        require(files.get(record["primary_notice"]) == record["primary_notice_sha256"],
                "unexpected primary notice for " + name)
        record["notice_files_in_dist_info"] = sum(".dist-info/" in f for f in files)
        record["additional_notice_files"] = len(files) - record["notice_files_in_dist_info"]
        checksums.update(files)
    return "".join(f"{h}  {f}\n" for f, h in sorted(checksums.items()))


def main():
    records = json.loads(MAIN.read_text())
    index = inventory(records)
    if sys.argv[1:] == ["--refresh-counts"]:
        MAIN.write_text(json.dumps(records, indent=2) + "\n")
        FILES.write_text(index)
    else:
        require(len(sys.argv) == 1, "unknown option")
        require(records == json.loads(MAIN.read_text()) and index == FILES.read_text(),
                "wheel notice inventory drift")
    print("PASS", len(records), "locked packages,", len(index.splitlines()), "notice files")


if __name__ == "__main__":
    main()
