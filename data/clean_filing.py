from bs4 import BeautifulSoup
from pathlib import Path
import re

def html_to_clean_text(html_path: Path) -> str:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()

if __name__ == "__main__":
    for label in ["corpus", "drift_corpus"]:
        for html_file in Path(f"../data/{label}").glob("*.html"):
            clean = html_to_clean_text(html_file)
            txt_path = html_file.with_suffix(".txt")
            txt_path.write_text(clean, encoding="utf-8")
            print(f"Cleaned -> {txt_path}")