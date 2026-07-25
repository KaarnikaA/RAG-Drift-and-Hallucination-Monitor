# src/trim_filing.py
from pathlib import Path

SECTION_START_MARKERS = [
    "Item 1.",       # Business
    "Item 1A.",      # Risk Factors
    "Item 7.",       # MD&A
]
SECTION_END_MARKER = "Item 9A."

def trim_filing(text: str) -> str:
    # Use the LAST occurrence of each start marker — the first occurrence(s)
    # are almost always in the table of contents, not the real section.
    start_idx = None
    for marker in SECTION_START_MARKERS:
        idx = text.rfind(marker)
        if idx != -1 and (start_idx is None or idx < start_idx):
            start_idx = idx

    if start_idx is None:
        start_idx = 0

    # Search for the end marker AFTER start_idx, so we skip past any
    # TOC references and land on the real section boundary.
    end_idx = text.find(SECTION_END_MARKER, start_idx + 1)

    if end_idx == -1 or end_idx <= start_idx:
        end_idx = len(text)

    return text[start_idx:end_idx]

if __name__ == "__main__":
    for label in ["corpus", "drift_corpus"]:
        for txt_file in Path(f"../data/{label}").glob("*.txt"):
            text = txt_file.read_text(encoding="utf-8")
            trimmed = trim_filing(text)
            txt_file.write_text(trimmed, encoding="utf-8")
            print(f"{txt_file.name}: {len(text)} chars -> {len(trimmed)} chars")