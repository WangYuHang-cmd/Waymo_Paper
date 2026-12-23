"""scripts/s59_nuplan_fetch.py: a zip member read by HTTP ranges equals the member of the local zip."""
from __future__ import annotations

import http.server
import importlib.util
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("s59", Path(__file__).resolve().parents[1] / "scripts" / "s59_nuplan_fetch.py")
s59 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s59)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves one file with HEAD and byte ranges, as S3 does."""
    data = b""

    def _head(self, status: int, first: int, last: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._head(200, 0, len(self.data) - 1)

    def do_GET(self) -> None:
        first, last = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
        last = min(last, len(self.data) - 1)
        self._head(206, first, last)
        self.wfile.write(self.data[first:last + 1])

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def served(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "split.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/", "")
        z.writestr("data/a.db", rng.integers(0, 4, 300_000, dtype=np.uint8).tobytes())      # compressible
        z.writestr("data/b.db", rng.bytes(50_000), compress_type=zipfile.ZIP_STORED)
    _RangeHandler.data = path.read_bytes()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/split.zip", path
    server.shutdown()


def test_directory_and_members_match_the_zip(served, tmp_path) -> None:
    url, path = served
    members = s59.zip_directory(url)
    with zipfile.ZipFile(path) as z:
        assert [(m["name"], m["crc"], m["csize"], m["usize"], m["offset"]) for m in members] == [
            (i.filename, i.CRC, i.compress_size, i.file_size, i.header_offset) for i in z.infolist()]
        for m in members[1:]:
            dest = tmp_path / Path(m["name"]).name
            s59.fetch(url, m, dest)
            assert dest.read_bytes() == z.read(m["name"]) and not dest.with_suffix(".part").exists()


def test_a_corrupt_member_is_refused_and_leaves_no_file(served, tmp_path) -> None:
    url, _ = served
    m = dict(s59.zip_directory(url)[1])
    m["crc"] ^= 1
    with pytest.raises(ValueError, match="crc"):
        s59.fetch(url, m, tmp_path / "a.db")
    assert not (tmp_path / "a.db").exists() and not (tmp_path / "a.part").exists()
