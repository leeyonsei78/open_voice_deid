"""OpenSLR 40 Zeroth-Korean을 로컬 data/zeroth에 내려받는 명시적 스크립트.

실행 전 공개 배포판·라이선스·checksum을 확인한다. 원음은 .gitignore의
data/ 아래에만 저장하고, SOURCE.json만 출처 증적으로 남긴다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import tarfile
import time
import urllib.request
from pathlib import Path


DEFAULT_URL = "https://openslr.org/resources/40/zeroth_korean.tar.gz"
SOURCE_PAGE = "https://www.openslr.org/40/"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, archive: Path, *, resume: bool = True) -> None:
    """Download with byte-range resume when a partial archive is present."""
    existing = archive.stat().st_size if resume and archive.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", None) or response.getcode()
        if existing and status == 206:
            mode = "ab"
            downloaded = existing
        else:
            # A server that ignores Range must not append the full archive.
            mode = "wb"
            downloaded = 0
        content_length = response.headers.get("Content-Length")
        total = downloaded + int(content_length) if content_length else None
        last_report = 0.0
        with archive.open(mode) as target:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                target.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if now - last_report >= 10:
                    suffix = f"/{total}" if total else ""
                    print(f"다운로드: {downloaded}{suffix} bytes", flush=True)
                    last_report = now
    if total is not None and downloaded != total:
        raise IOError(f"다운로드 크기 불일치: expected={total} actual={downloaded}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/zeroth")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--sha256", default=None, help="배포판 확인 후 기대 SHA-256")
    ap.add_argument("--yes", action="store_true", help="다운로드 확인 생략")
    ap.add_argument("--no-resume", action="store_true", help="기존 부분 다운로드를 버리고 처음부터 받기")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "zeroth_korean.download"
    if not args.yes:
        answer = input(f"{args.url}를 공개 CC BY 4.0 자료로 {archive}에 다운로드할까요? [y/N] ")
        if answer.lower() != "y":
            return 1
    _download(args.url, archive, resume=not args.no_resume)
    digest = sha256(archive)
    archive_bytes = archive.stat().st_size
    if args.sha256 and digest.lower() != args.sha256.lower():
        archive.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 불일치: expected={args.sha256} actual={digest}")
    with tarfile.open(archive, "r:*") as tf:
        tf.extractall(out, filter="data")
    archive.unlink(missing_ok=True)
    source = {
        "dataset": "Zeroth-Korean",
        "source_page": SOURCE_PAGE,
        "source_url": args.url,
        "license": "CC BY 4.0",
        "archive_filename": "zeroth_korean.tar.gz",
        "archive_bytes": archive_bytes,
        "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "archive_sha256": digest,
        "note": "배포판에 포함된 화자·발화 수는 adapter 실행 manifest에서 기록한다.",
    }
    (out / "SOURCE.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "SOURCE.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
