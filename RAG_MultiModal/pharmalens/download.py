"""Download manufacturer label PDFs from DailyMed.

Usage:  python -m pharmalens.download [--limit N]
"""
import argparse
import json
import time

import requests

from . import config

API = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"
PDF_URL = "https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={setid}"


def find_setid(drug: dict) -> dict | None:
    """Return the first SPL whose title contains every `match` substring."""
    for page in range(1, 6):
        r = requests.get(API, params={"drug_name": drug["brand"], "pagesize": 100, "page": page}, timeout=30)
        r.raise_for_status()
        body = r.json()
        for spl in body["data"]:
            title = spl["title"].upper()
            if all(m.upper() in title for m in drug["match"]):
                return spl
        if page >= body["metadata"]["total_pages"]:
            break
    return None


def download(limit: int | None = 10) -> list[dict]:
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(config.MANIFEST.read_text()) if config.MANIFEST.exists() else {}
    success = 0
    for drug in config.DRUGS[:limit]:
        brand = drug["brand"]
        path = config.PDF_DIR / f"{brand}.pdf"
        if path.exists() and brand in manifest:
            print(f"[skip] {brand} already downloaded")
            continue
        spl = find_setid(drug)
        if not spl:
            print(f"[miss] {brand}: no SPL matched {drug['match']}")
            continue
        r = requests.get(PDF_URL.format(setid=spl["setid"]), timeout=120)
        r.raise_for_status()
        if not r.content.startswith(b"%PDF"):
            print(f"[fail] {brand}: response was not a PDF")
            continue
        path.write_bytes(r.content)
        manifest[brand] = {
            "brand": brand,
            "setid": spl["setid"],
            "title": spl["title"],
            "published_date": spl["published_date"],
            "file": path.name,
            "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={spl['setid']}",
        }
        print(f"[ok]   {brand}: {len(r.content) / 1e6:.1f} MB  ({spl['title'][:70]})")
        success += 1
        time.sleep(0.5)  # be polite to the public API

    config.MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"Downloaded {success} drugs...")
    return list(manifest.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    download(ap.parse_args().limit)
