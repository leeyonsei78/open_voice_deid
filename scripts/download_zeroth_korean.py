"""OpenSLR 40 Zeroth-Korean을 로컬 data/zeroth에 내려받는 명시적 스크립트.

실행 전 공개 배포판·라이선스·checksum을 확인한다. 원음은 .gitignore의
data/ 아래에만 저장하고, SOURCE.json만 출처 증적으로 남긴다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path


DEFAULT_URL = "https://openslr.org/resources/40/zeroth_korean.tar.gz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/zeroth")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--sha256", default=None, help="배포판 확인 후 기대 SHA-256")
    ap.add_argument("--yes", action="store_true", help="다운로드 확인 생략")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "zeroth_korean.download"
    if not args.yes:
        answer = input(f"{args.url}를 공개 CC BY 4.0 자료로 {archive}에 다운로드할까요? [y/N] ")
        if answer.lower() != "y":
            return 1
    urllib.request.urlretrieve(args.url, archive)
    digest = sha256(archive)
    if args.sha256 and digest.lower() != args.sha256.lower():
        archive.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 불일치: expected={args.sha256} actual={digest}")
    with tarfile.open(archive, "r:*") as tf:
        tf.extractall(out, filter="data")
    archive.unlink(missing_ok=True)
    source = {
        "dataset": "Zeroth-Korean",
        "source_url": args.url,
        "license": "CC BY 4.0",
        "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "archive_sha256": digest,
        "note": "배포판에 포함된 화자·발화 수는 adapter 실행 manifest에서 기록한다.",
    }
    (out / "SOURCE.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out / "SOURCE.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
