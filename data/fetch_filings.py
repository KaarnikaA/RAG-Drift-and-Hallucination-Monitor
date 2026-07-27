# src/fetch_filings.py
import requests
import time
from pathlib import Path

HEADERS = {"User-Agent": "Kaarnika A kaarnika@example.com"}

CIK = "0000019617"  # JPMorgan Chase
BASE = "https://data.sec.gov"

#Can be used to find archive dynamically, but here we focus on a specific file for demo purpose
# def get_filing_list(cik: str = CIK):
#     url = f"{BASE}/submissions/CIK{cik}.json"
#     resp = requests.get(url, headers=HEADERS)
#     resp.raise_for_status()
#     return resp.json()

def get_archive_filings(archive_filename: str):
    """Older filings live in separate paginated archive files, not in 'recent'."""
    url = f"{BASE}/submissions/{archive_filename}"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()

def find_10k_in_archive(archive_json, count=1):
    """Archive JSON is a flat object (no 'recent' wrapper) with the same list structure."""
    results = []
    for i, form in enumerate(archive_json["form"]):
        if form == "10-K":
            results.append((
                archive_json["filingDate"][i],
                archive_json["accessionNumber"][i].replace("-", ""),
                archive_json["primaryDocument"][i],
            ))
        if len(results) >= count:
            break
    return results

def download_filing(cik: str, accession: str, doc: str, out_path: Path):
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{doc}"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    out_path.write_text(resp.text, encoding="utf-8")
    time.sleep(0.2)

if __name__ == "__main__":
    # Fetch the prior year's 10-K from the archive for the drift corpus
    archive = get_archive_filings("CIK0000019617-submissions-005.json")
    older_10ks = find_10k_in_archive(archive, count=1)

    if not older_10ks:
        print("No 10-K found in this archive file — check adjacent archive files (004 or 006).")
    else:
        date, accession, doc = older_10ks[0]
        out_dir = Path("../data/drift_corpus")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"jpm_10k_{date}.html"
        print(f"Downloading {date} -> {out_path}")
        download_filing(CIK, accession, doc, out_path)
