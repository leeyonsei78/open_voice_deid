from pathlib import Path

from scripts import download_zeroth_korean as downloader


class _RangeResponse:
    status = 206
    headers = {"Content-Length": "4"}

    def __init__(self):
        self._chunks = [b"cd", b"ef", b""]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def getcode(self):
        return self.status

    def read(self, _size):
        return self._chunks.pop(0)


def test_download_resumes_existing_partial_archive(tmp_path, monkeypatch):
    archive = Path(tmp_path) / "zeroth_korean.download"
    archive.write_bytes(b"ab")
    requests = []

    def urlopen(request):
        requests.append(request)
        return _RangeResponse()

    monkeypatch.setattr(downloader.urllib.request, "urlopen", urlopen)
    downloader._download("https://example.test/data.tar.gz", archive)

    assert requests[0].headers["Range"] == "bytes=2-"
    assert archive.read_bytes() == b"abcdef"
