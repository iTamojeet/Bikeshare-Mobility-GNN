"""Public S3 bucket listing + resilient downloads (no credentials needed)."""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Bikeshare-Mobility-GNN/0.1 (research; github.com/iTamojeet)"}


def http_get(url: str, params: dict | None = None, retries: int = 4, timeout: int = 120,
             stream: bool = False) -> requests.Response:
    last: Exception | None = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, stream=stream, headers=HEADERS)
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # network or HTTP error
            last = e
            time.sleep(2 ** i)
    raise RuntimeError(f"GET failed after {retries} tries: {url} ({last})")


def parse_listing(xml_text: str) -> tuple[list[tuple[str, int]], str | None]:
    """Parse an S3 ListObjectsV2 response -> ([(key, size)], next_token_or_None)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise RuntimeError("Bucket did not return an XML listing (is the URL a bucket root?)") from e
    out = []
    for c in root.iterfind(".//{*}Contents"):
        out.append((c.find("{*}Key").text, int(c.find("{*}Size").text)))
    trunc = root.find("{*}IsTruncated")
    token = None
    if trunc is not None and (trunc.text or "").strip().lower() == "true":
        nt = root.find("{*}NextContinuationToken")
        token = nt.text if nt is not None else None
    return out, token


def list_keys(base_url: str, prefix: str = "") -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        page, token = parse_listing(http_get(base_url + "/", params=params).text)
        keys += page
        if not token:
            return keys


def select_month_keys(listing: list[tuple[str, int]], key_regex: str,
                      months: list[str]) -> dict[str, tuple[str, int]]:
    """Map YYYYMM -> (key, size). If several zips match a month, keep the largest."""
    rx = re.compile(key_regex)
    wanted = set(months)
    best: dict[str, tuple[str, int]] = {}
    for key, size in listing:
        m = rx.match(Path(key).name)
        if not m or not key.lower().endswith(".zip"):
            continue
        ym = m.group("ym")
        if ym in wanted and (ym not in best or size > best[ym][1]):
            best[ym] = (key, size)
    return best


def _zip_ok(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_file(url: str, dest: Path, expected_size: int | None = None) -> str:
    """Download to dest atomically. Returns 'skipped' or 'downloaded'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size) and _zip_ok(dest):
        return "skipped"
    part = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        r = http_get(url, stream=True, timeout=300)
        with open(part, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        if expected_size is not None and part.stat().st_size != expected_size:
            time.sleep(2 ** attempt)
            continue
        if not _zip_ok(part):
            time.sleep(2 ** attempt)
            continue
        part.replace(dest)
        return "downloaded"
    part.unlink(missing_ok=True)
    raise RuntimeError(f"Download failed integrity checks: {url}")
