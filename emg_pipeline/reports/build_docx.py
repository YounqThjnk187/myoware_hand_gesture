"""Build STATUS_AND_ROADMAP.docx: the main report + figures + claims table + analysis file index in one Word file.

Needs pandoc (pip install pypandoc_binary) and python-docx; used only to build this document.
Run from the repo root:  python -m emg_pipeline.reports.build_docx
"""

import re
from pathlib import Path

import pandas as pd
import pypandoc
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for manual tweaks)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).resolve().parent
SRC = HERE / "STATUS_AND_ROADMAP.md"
CLAIMS = HERE / "CLAIMS_TO_SOURCES.csv"
OUT = HERE / "STATUS_AND_ROADMAP.docx"
TITLE = "emg_pipeline: Status trước/sau Bước 0 (LOSO) và Roadmap Bước 1–7"
EXTRA_FIGURES = [
    ("figures/fig_d_psd_ds1.png", "Hình D. PSD Welch của DS1: thô, lọc hiện tại (notch 50 Hz) và minh họa notch 60 Hz (Bước 1)."),
    ("figures/fig_f_calibration_shift.png", "Hình F. Lệch giữa hệ số hiệu chuẩn riêng và hệ số chung của fold; tương quan với acc LOSO (Bước 2)."),
    ("figures/fig_b2_subject_model_heatmap.png", "Hình B2. Acc LOSO theo người × mô hình, sắp theo độ khó (mục 1.3)."),
]
ANALYSIS_DESC = {
    "a00": "trích text docx cũ để đối chiếu", "a01": "thống kê LOSO, trước/sau, confusion, gate, timing",
    "a02": "lệch thang hiệu chuẩn theo người", "a03": "PSD + QC trial (nhiễu, đầu/cuối trial)",
    "a04": "predict() vs argmax proba, vote trên trial split", "a05": "timeline + Gantt",
    "a06": "sụp lớp theo người", "a07": "kích thước model production vs eval",
    "a08": "git, hash so với trước Bước 0, unittest", "a09": "power của tiêu chí gate",
}


def md_cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def transform(md: str) -> str:
    lines = md.splitlines()
    md = "\n".join(lines[1:]) if lines and lines[0].startswith("# ") else md  # title goes to metadata
    md = re.sub(r"## Mục lục\n.*?\n---\n", "", md, flags=re.S)  # replaced by the Word TOC
    md = re.sub(r"(!\[[^\]]*\]\([^)]+\))", r"\1{width=16cm}", md)

    def link(m):
        text, target = m.group(1), m.group(2)
        if target.startswith("#"):
            return text
        name = Path(target).name
        return text if name in text or text in target else "{} (`{}`)".format(text, target)

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", link, md)


def appendices() -> str:
    parts = ["\n\n## Phụ lục A. Hình bổ sung\n"]
    for path, cap in EXTRA_FIGURES:
        parts.append("![{}]({}){{width=16cm}}\n".format(cap, path))
    c = pd.read_csv(CLAIMS)
    parts.append("\n## Phụ lục B. Bảng truy vết số liệu (CLAIMS_TO_SOURCES.csv)\n")
    parts.append("Mỗi dòng là một con số hoặc khẳng định trong báo cáo, kèm nhãn và file nguồn (đường dẫn tính từ thư mục gốc repo).\n")
    cols = ["id", "section", "claim", "value", "label", "source", "locator"]
    parts.append("| " + " | ".join(cols) + " |")
    parts.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, r in c.iterrows():
        parts.append("| " + " | ".join(md_cell(r[k]) for k in cols) + " |")
    parts.append("\n## Phụ lục C. Danh mục script và đầu ra phân tích\n")
    parts.append("Tất cả nằm trong `emg_pipeline/reports/analysis/` (script) và `analysis/out/` (đầu ra); chỉ đọc dữ liệu và artifacts.\n")
    parts.append("| Mã | Nội dung | Script | Đầu ra |")
    parts.append("|---|---|---|---|")
    outs = sorted(p.name for p in (HERE / "analysis" / "out").iterdir())
    for key, desc in ANALYSIS_DESC.items():
        script = next((p.name for p in (HERE / "analysis").glob(key + "_*.py")), "(lệnh shell)")
        files = ", ".join(o for o in outs if o.startswith(key + "_"))
        parts.append("| {} | {} | {} | {} |".format(key, desc, script, md_cell(files)))
    return "\n".join(parts) + "\n"


def set_cell_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), "999999")
        borders.append(el)
    tbl_pr.append(borders)


def shade(cell, color: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), color)
    cell._tc.get_or_add_tcPr().append(shd)


def polish(path: Path) -> None:
    doc = Document(str(path))
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(1.8)
        s.top_margin = s.bottom_margin = Cm(1.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for i, table in enumerate(doc.tables):
        set_cell_borders(table)
        big = len(table.rows) > 60
        for r, row in enumerate(table.rows):
            for cell in row.cells:
                if r == 0:
                    shade(cell, "DCE6F1")
                for p in cell.paragraphs:
                    p.paragraph_format.space_after = Pt(0)
                    for run in p.runs:
                        run.font.size = Pt(7.5 if big else 9)
                        if r == 0:
                            run.font.bold = True
    doc.save(str(path))


def main() -> None:
    md = transform(SRC.read_text(encoding="utf-8")) + appendices()
    pypandoc.convert_text(
        md, "docx", format="markdown+pipe_tables+implicit_figures", outputfile=str(OUT),
        extra_args=["--toc", "--toc-depth=4", "--resource-path={}".format(HERE),
                    "--metadata=title:{}".format(TITLE), "--metadata=lang:vi-VN"])
    polish(OUT)
    d = Document(str(OUT))
    print("Saved {} ({:.1f} MB): {} paragraphs, {} tables, {} images".format(
        OUT, OUT.stat().st_size / 2 ** 20, len(d.paragraphs), len(d.tables), len(d.inline_shapes)))


if __name__ == "__main__":
    main()
