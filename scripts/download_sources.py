from __future__ import annotations

import json
import ssl
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "source_catalog.json"
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "download_manifest.json"


def fetch_bytes(url: str) -> tuple[bytes, str]:
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OphthalmologyKnowledgeAgent/1.0"
        },
    )
    context = ssl.create_default_context()
    with urlopen(request, context=context, timeout=60) as response:
        content_type = response.headers.get("Content-Type", "application/octet-stream")
        return response.read(), content_type


def fetch_with_curl(url: str) -> tuple[bytes, str]:
    result = subprocess.run(
        ["curl.exe", "-L", "--silent", "--show-error", url],
        check=True,
        capture_output=True,
    )
    return result.stdout, "text/html; charset=utf-8"


def extension_for(source_type: str, content_type: str) -> str:
    if source_type == "json" or "json" in content_type:
        return ".json"
    if "pdf" in content_type:
        return ".pdf"
    return ".html"


def main() -> int:
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    manifest: list[dict] = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for item in catalog:
        source_id = item["id"]
        source_url = item["url"]
        source_type = item["source_type"]

        try:
            try:
                payload, content_type = fetch_bytes(source_url)
            except (HTTPError, URLError, TimeoutError, OSError):
                payload, content_type = fetch_with_curl(source_url)
            suffix = extension_for(source_type, content_type)
            output_path = RAW_DIR / f"{source_id}{suffix}"
            output_path.write_bytes(payload)
            manifest.append(
                {
                    **item,
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "content_type": content_type,
                    "output_file": str(output_path.relative_to(ROOT)).replace("\\", "/"),
                    "status": "ok",
                    "bytes": len(payload),
                }
            )
            print(f"OK   {source_id} -> {output_path.name}")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            manifest.append(
                {
                    **item,
                    "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"ERR  {source_id} -> {exc}", file=sys.stderr)

    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved manifest to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
