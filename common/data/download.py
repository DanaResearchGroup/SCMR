"""Download RDB7 files from Zenodo and verify them against pinned checksums.

Run from the repository root:

    python baseline/data/download.py                 # ccsdtf12_dz.csv only
    python baseline/data/download.py --files ccsdtf12_dz.csv wb97xd3.csv
    python baseline/data/download.py --pin           # first download only: pin checksums

The file list, download links, sizes and md5 checksums are read from the Zenodo
REST API (https://zenodo.org/api/records/<record>). The default record is RDB7
v1.0.1 (6618262), the latest version that contains ccsdtf12_dz.csv. Files are streamed to
``baseline/data/raw/<name>.part`` and renamed once their md5 matches Zenodo's.

Verification:
  * normal mode: each file must match both the md5 published by Zenodo and the
    md5, sha256 and size pinned in ``baseline/data/checksums.json``;
  * ``--pin``: the file is checked against Zenodo's md5 and its md5, sha256 and
    size are then written to ``checksums.json`` (used once, on first download).
A file that is already present and verified is not downloaded again. On any
mismatch the script exits with a non-zero status and deletes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# RDB7 Zenodo record v1.0.1 (DOI 10.5281/zenodo.6618262). The latest version, v1.1.0
# (record 13328872, 2024), holds only ccsdtf12_dz_individual_heats_of_formation.csv; the
# barrier files such as ccsdtf12_dz.csv are published in v1.0.1 and are not carried over.
RECORD_ID = "6618262"
API_URL = "https://zenodo.org/api/records/{record_id}"
DEFAULT_FILES = ["ccsdtf12_dz.csv"]
DEFAULT_RAW_DIR = Path("baseline/data/raw")
DEFAULT_CHECKSUMS = Path("baseline/data/checksums.json")
CHUNK = 1 << 20
TIMEOUT = 60  # seconds, per request
# Zenodo answers 403 to the default "python-requests/<version>" User-Agent.
USER_AGENT = "rdb7-baseline-download/1.0"


class DownloadError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Hashing and the checksum file
# ---------------------------------------------------------------------------
def file_digests(path: Path) -> dict:
    md5, sha = hashlib.md5(), hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "size_bytes": size}


def load_checksums(path: Path) -> dict:
    if not path.exists():
        return {"record_id": RECORD_ID, "files": {}}
    data = json.loads(path.read_text())
    data.setdefault("files", {})
    return data


def save_checksums(path: Path, data: dict) -> None:
    data["files"] = dict(sorted(data["files"].items()))
    path.write_text(json.dumps(data, indent=2) + "\n")


def compare_to_pin(name: str, digests: dict, pins: dict) -> list[str]:
    """Problems found when comparing a file's digests to its pinned values."""
    pin = pins.get("files", {}).get(name)
    if not pin:
        return [f"no pinned checksum for {name}; run with --pin"]
    problems = []
    for key in ("md5", "sha256", "size_bytes"):
        if key in pin and pin[key] != digests[key]:
            problems.append(f"{name}: {key} is {digests[key]}, pinned value is {pin[key]}")
    return problems


# ---------------------------------------------------------------------------
# Zenodo record metadata
# ---------------------------------------------------------------------------
def fetch_record(session, record_id: str = RECORD_ID) -> dict:
    url = API_URL.format(record_id=record_id)
    resp = session.get(url, timeout=TIMEOUT, headers={"Accept": "application/json"})
    resp.raise_for_status()
    return resp.json()


def record_files(record: dict) -> dict[str, dict]:
    """Map file name -> {url, size, md5} from a Zenodo record JSON.

    Handles both the list form (``"files": [...]``) and the newer
    ``"files": {"entries": ...}`` form of the API.
    """
    files = record.get("files", [])
    if isinstance(files, dict):
        files = files.get("entries", files)
        if isinstance(files, dict):
            files = [dict(v, key=v.get("key", k)) for k, v in files.items()]
    record_id = str(record.get("id", RECORD_ID))
    out = {}
    for f in files:
        name = f.get("key") or f.get("filename")
        checksum = f.get("checksum", "")
        md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
        links = f.get("links", {})
        url = (links.get("content") or links.get("self") or links.get("download")
               or f"https://zenodo.org/records/{record_id}/files/{name}?download=1")
        out[name] = {"url": url, "size": f.get("size", f.get("filesize")), "md5": md5}
    return out


def record_meta(record: dict) -> dict:
    meta = record.get("metadata", {})
    record_id = str(record.get("id", RECORD_ID))
    return {
        "record_id": record_id,
        "url": record.get("links", {}).get("self_html") or f"https://zenodo.org/records/{record_id}",
        "version": meta.get("version"),
        "doi": record.get("doi") or meta.get("doi"),
        "title": meta.get("title"),
    }


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def stream_to(session, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with session.get(url, stream=True, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK):
                if chunk:
                    fh.write(chunk)


def process_file(name: str, entry: dict, raw_dir: Path, pins: dict, pin_mode: bool,
                 session) -> tuple[bool, dict | None, list[str]]:
    """Fetch (if needed) and verify one file.

    Returns (ok, digests, messages). Never deletes a file.
    """
    msgs: list[str] = []
    dest = raw_dir / name
    if dest.exists():
        digests = file_digests(dest)
        msgs.append(f"{name}: already present ({digests['size_bytes']} bytes), verifying")
    else:
        part = raw_dir / (name + ".part")
        msgs.append(f"{name}: downloading {entry['url']}")
        stream_to(session, entry["url"], part)
        digests = file_digests(part)
        if entry.get("md5") and digests["md5"] != entry["md5"]:
            msgs.append(f"{name}: md5 {digests['md5']} does not match Zenodo's {entry['md5']}; "
                        f"partial file kept at {part}")
            return False, digests, msgs
        part.replace(dest)

    problems = []
    if not entry.get("md5"):
        problems.append(f"{name}: Zenodo did not publish an md5 for this file")
    elif digests["md5"] != entry["md5"]:
        problems.append(f"{name}: md5 {digests['md5']} does not match Zenodo's {entry['md5']}")
    if entry.get("size") is not None and digests["size_bytes"] != entry["size"]:
        problems.append(f"{name}: size {digests['size_bytes']} does not match Zenodo's {entry['size']}")
    if problems:
        msgs.extend(problems)
        msgs.append(f"{name}: nothing deleted; inspect or remove {dest} by hand")
        return False, digests, msgs

    if pin_mode:
        msgs.append(f"{name}: matches Zenodo md5; pinning md5, sha256 and size")
        return True, digests, msgs

    pin_problems = compare_to_pin(name, digests, pins)
    if pin_problems:
        msgs.extend(pin_problems)
        return False, digests, msgs
    msgs.append(f"{name}: verified (md5 {digests['md5']}, sha256 {digests['sha256']})")
    return True, digests, msgs


def run(files: list[str], raw_dir: Path, checksums_path: Path, pin_mode: bool,
        session, record_id: str = RECORD_ID, log=print) -> int:
    pins = load_checksums(checksums_path)
    try:
        record = fetch_record(session, record_id)
    except Exception as exc:  # network errors, HTTP errors, bad JSON
        log(f"could not read the Zenodo record {record_id}: {exc}")
        return 2
    entries = record_files(record)
    missing = [f for f in files if f not in entries]
    if missing:
        log(f"not in Zenodo record {record_id}: {', '.join(missing)}; "
            f"available: {', '.join(sorted(entries))}")
        return 2

    all_ok = True
    for name in files:
        try:
            ok, digests, msgs = process_file(name, entries[name], raw_dir, pins, pin_mode, session)
        except Exception as exc:
            ok, digests, msgs = False, None, [f"{name}: download failed: {exc}"]
        for m in msgs:
            log(m)
        all_ok &= ok
        if ok and pin_mode and digests is not None:
            old = pins["files"].get(name)
            if old and any(old.get(k) != digests[k] for k in ("md5", "sha256", "size_bytes")):
                log(f"{name}: replacing the previously pinned values {old}")
            pins["files"][name] = {"md5": digests["md5"], "sha256": digests["sha256"],
                                   "size_bytes": digests["size_bytes"]}

    if pin_mode:
        meta = record_meta(record)
        for key, value in meta.items():
            if value is not None:
                pins[key] = value
        save_checksums(checksums_path, pins)
        log(f"updated {checksums_path}")
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES,
                    help="file names in the Zenodo record (default: %(default)s)")
    ap.add_argument("--pin", action="store_true",
                    help="write md5, sha256 and size of the verified files to the checksum file")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    ap.add_argument("--record-id", default=RECORD_ID)
    args = ap.parse_args(argv)

    import requests  # imported here so the helpers above can be used without it

    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        return run(args.files, args.raw_dir, args.checksums, args.pin, session, args.record_id)


if __name__ == "__main__":
    sys.exit(main())
