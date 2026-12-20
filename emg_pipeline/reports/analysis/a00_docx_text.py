"""Read-only: extract plain text of the project .docx reports (stdlib zipfile) and list keyword hits.

Used to trace claims of earlier reports (60/180 Hz peaks, channel-muscle mapping, overlap) to a file.
Run from the repo root:  python emg_pipeline/reports/analysis/a00_docx_text.py
"""

import re
import zipfile
from pathlib import Path

from emg_pipeline import config

OUT = Path(__file__).resolve().parent / "out"
DOCS = ["DS1_Dataset_Report.docx", "EMG_Pipeline_Results_Report.docx"]
KEYWORDS = r"60 ?Hz|180 ?Hz|50 ?Hz|notch|Mexico|México|kênh 1|kênh 3|channel 1|channel 3|flexor|extensor|" \
           r"overlap|chồng|87 |81 |trial 100|0[.,]1 điểm|predict\(|Raspberry"


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(str(path)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hits = []
    for name in DOCS:
        text = docx_text(config.ROOT / "Document" / name)
        (OUT / (Path(name).stem + ".txt")).write_text(text, encoding="utf-8")
        for k, line in enumerate(text.splitlines(), start=1):
            if re.search(KEYWORDS, line, flags=re.I):
                hits.append("{}:{}: {}".format(name, k, line.strip()[:300]))
    (OUT / "a00_docx_keyword_hits.txt").write_text("\n".join(hits), encoding="utf-8")
    print("\n".join(hits))


if __name__ == "__main__":
    main()
