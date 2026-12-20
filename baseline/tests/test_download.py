"""Tests for baseline/data/download.py. No network: HTTP is replaced by a fake session."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dl = _load("scmr_download", "baseline/data/download.py")

NAME = "ccsdtf12_dz.csv"
CONTENT = b"idx,rsmi,psmi,ea,dh,rmg_family\n0,a,b,1.0,2.0,fam\n" * 50
FILE_URL = f"https://zenodo.org/api/records/{dl.RECORD_ID}/files/{NAME}/content"


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


class FakeResponse:
    def __init__(self, json_data=None, content=b"", status=200):
        self._json, self._content, self.status = json_data, content, status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self._json

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._content), 7):  # small chunks to exercise streaming
            yield self._content[i:i + 7]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, record, contents):
        self.record, self.contents, self.calls = record, contents, []
        self.headers = {}

    def get(self, url, **kwargs):
        self.calls.append(url)
        if url == dl.API_URL.format(record_id=dl.RECORD_ID):
            return FakeResponse(json_data=self.record)
        if url in self.contents:
            return FakeResponse(content=self.contents[url])
        return FakeResponse(status=404)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def downloads(self):
        return [c for c in self.calls if "/files/" in c]


def make_record(published_md5=None, size=None):
    return {
        "id": int(dl.RECORD_ID),
        "doi": f"10.5281/zenodo.{dl.RECORD_ID}",
        "metadata": {"version": "v1.0.1", "title": "RDB7"},
        "files": [
            {"key": NAME, "size": len(CONTENT) if size is None else size,
             "checksum": "md5:" + (published_md5 or md5(CONTENT)),
             "links": {"self": FILE_URL}},
            {"key": "wb97xd3.csv", "size": 3, "checksum": "md5:" + md5(b"abc"),
             "links": {"self": "https://zenodo.org/api/records/x/files/wb97xd3.csv/content"}},
        ],
    }


@pytest.fixture
def paths(tmp_path):
    raw = tmp_path / "raw"
    ck = tmp_path / "checksums.json"
    ck.write_text(json.dumps({"record_id": dl.RECORD_ID, "version": "v1.0.1",
                              "doi": f"10.5281/zenodo.{dl.RECORD_ID}", "files": {}}))
    return raw, ck


def run(raw, ck, session, pin=False, files=(NAME,)):
    log = []
    code = dl.run(list(files), raw, ck, pin, session, log=log.append)
    return code, "\n".join(log)


def test_record_files_list_and_entries_forms():
    rec = make_record()
    entries = dl.record_files(rec)
    assert entries[NAME] == {"url": FILE_URL, "size": len(CONTENT), "md5": md5(CONTENT)}
    rec2 = dict(rec, files={"entries": {NAME: {"size": 5, "checksum": "md5:ff",
                                               "links": {"content": "https://x/content"}}}})
    assert dl.record_files(rec2)[NAME] == {"url": "https://x/content", "size": 5, "md5": "ff"}
    meta = dl.record_meta(rec)
    assert meta["version"] == "v1.0.1" and meta["doi"].endswith(dl.RECORD_ID)


def test_pin_mode_downloads_and_pins(paths):
    raw, ck = paths
    sess = FakeSession(make_record(), {FILE_URL: CONTENT})
    code, log = run(raw, ck, sess, pin=True)
    assert code == 0, log
    assert (raw / NAME).read_bytes() == CONTENT
    assert not (raw / (NAME + ".part")).exists()
    pins = json.loads(ck.read_text())
    assert pins["files"][NAME] == {"md5": md5(CONTENT),
                                   "sha256": hashlib.sha256(CONTENT).hexdigest(),
                                   "size_bytes": len(CONTENT)}
    assert pins["version"] == "v1.0.1" and pins["record_id"] == dl.RECORD_ID


def test_normal_mode_without_pin_says_run_with_pin(paths):
    raw, ck = paths
    sess = FakeSession(make_record(), {FILE_URL: CONTENT})
    code, log = run(raw, ck, sess)
    assert code == 1
    assert f"no pinned checksum for {NAME}; run with --pin" in log
    assert (raw / NAME).exists()  # nothing deleted
    assert json.loads(ck.read_text())["files"] == {}  # normal mode never writes pins


def test_present_and_verified_file_is_skipped(paths):
    raw, ck = paths
    run(raw, ck, FakeSession(make_record(), {FILE_URL: CONTENT}), pin=True)
    sess = FakeSession(make_record(), {FILE_URL: CONTENT})
    code, log = run(raw, ck, sess)
    assert code == 0, log
    assert sess.downloads() == []
    assert "verified" in log


def test_local_file_changed_after_pin_fails_and_is_kept(paths):
    raw, ck = paths
    run(raw, ck, FakeSession(make_record(), {FILE_URL: CONTENT}), pin=True)
    (raw / NAME).write_bytes(CONTENT + b"x")
    code, log = run(raw, ck, FakeSession(make_record(), {FILE_URL: CONTENT}))
    assert code == 1
    assert "does not match Zenodo" in log
    assert (raw / NAME).read_bytes() == CONTENT + b"x"


def test_pinned_value_mismatch_fails(paths):
    raw, ck = paths
    run(raw, ck, FakeSession(make_record(), {FILE_URL: CONTENT}), pin=True)
    pins = json.loads(ck.read_text())
    pins["files"][NAME]["sha256"] = "0" * 64
    ck.write_text(json.dumps(pins))
    code, log = run(raw, ck, FakeSession(make_record(), {FILE_URL: CONTENT}))
    assert code == 1
    assert "sha256" in log and "pinned value" in log
    assert (raw / NAME).exists()


def test_download_with_wrong_md5_keeps_part_file_and_does_not_pin(paths):
    raw, ck = paths
    sess = FakeSession(make_record(published_md5="0" * 32), {FILE_URL: CONTENT})
    code, log = run(raw, ck, sess, pin=True)
    assert code == 1
    assert not (raw / NAME).exists()
    assert (raw / (NAME + ".part")).read_bytes() == CONTENT
    assert json.loads(ck.read_text())["files"] == {}


def test_size_mismatch_fails(paths):
    raw, ck = paths
    code, log = run(raw, ck, FakeSession(make_record(size=1), {FILE_URL: CONTENT}), pin=True)
    assert code == 1 and "size" in log


def test_unknown_file_name(paths):
    raw, ck = paths
    code, log = run(raw, ck, FakeSession(make_record(), {}), files=("nope.csv",))
    assert code == 2
    assert "nope.csv" in log and "wb97xd3.csv" in log


def test_record_unreachable(paths):
    raw, ck = paths

    class Down(FakeSession):
        def get(self, url, **kw):
            raise ConnectionError("blocked")

    code, log = run(raw, ck, Down({}, {}))
    assert code == 2 and "could not read the Zenodo record" in log


def test_main_uses_requests_session(paths, monkeypatch):
    raw, ck = paths
    import requests

    monkeypatch.setattr(requests, "Session", lambda: FakeSession(make_record(), {FILE_URL: CONTENT}))
    assert dl.main(["--pin", "--raw-dir", str(raw), "--checksums", str(ck)]) == 0
    assert dl.main(["--raw-dir", str(raw), "--checksums", str(ck)]) == 0


def test_main_sets_user_agent(paths, monkeypatch):
    """Zenodo answers 403 to the default python-requests User-Agent."""
    raw, ck = paths
    import requests

    sessions = []

    def make():
        sessions.append(FakeSession(make_record(), {FILE_URL: CONTENT}))
        return sessions[-1]

    monkeypatch.setattr(requests, "Session", make)
    assert dl.main(["--pin", "--raw-dir", str(raw), "--checksums", str(ck)]) == 0
    assert sessions[0].headers["User-Agent"] == dl.USER_AGENT
    assert "python-requests" not in dl.USER_AGENT


def test_committed_checksums_pin_the_barrier_file():
    data = json.loads((ROOT / "baseline/data/checksums.json").read_text())
    pin = data["files"]["ccsdtf12_dz.csv"]
    assert pin["md5"] == "17844413d85ef28dbd55e51a164cb357"
    assert len(pin["sha256"]) == 64 and pin["size_bytes"] == 3809846


def test_committed_checksum_file_is_valid():
    data = json.loads((ROOT / "baseline/data/checksums.json").read_text())
    assert data["record_id"] == dl.RECORD_ID
    assert "files" in data and isinstance(data["files"], dict)
