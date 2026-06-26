from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
ORDERED_RE = re.compile(r"^\d+\.\s+(.*)$")
INLINE_RE = re.compile(
    r"(\[([^\]]+)\]\(([^)]+)\)|\*\*([^*]+)\*\*|`([^`]+)`|\*([^*]+)\*)"
)


def set_run_font(run, ascii_font: str = "Times New Roman", east_asia_font: str = "宋体") -> None:
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)


def add_inline_runs(paragraph, text: str) -> None:
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos : match.start()])
            set_run_font(run)

        if match.group(2) is not None:
            run = paragraph.add_run(match.group(2))
            run.underline = True
            set_run_font(run)
        elif match.group(4) is not None:
            run = paragraph.add_run(match.group(4))
            run.bold = True
            set_run_font(run)
        elif match.group(5) is not None:
            run = paragraph.add_run(match.group(5))
            run.font.name = "Consolas"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
        elif match.group(6) is not None:
            run = paragraph.add_run(match.group(6))
            run.italic = True
            set_run_font(run)

        pos = match.end()

    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run)


def is_table_block(line: str) -> bool:
    return line.strip().startswith("|") and line.strip().endswith("|")


def parse_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def apply_document_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for level in range(1, 4):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_table(doc: Document, table_lines: list[str]) -> None:
    rows = [parse_table_row(line) for line in table_lines]
    if len(rows) < 2:
        return

    header = rows[0]
    body = rows[2:] if len(rows) >= 2 else []
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"

    for i, cell_text in enumerate(header):
        paragraph = table.rows[0].cells[i].paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(cell_text)
        run.bold = True
        set_run_font(run)

    for row in body:
        cells = table.add_row().cells
        for i, cell_text in enumerate(row):
            paragraph = cells[i].paragraphs[0]
            add_inline_runs(paragraph, cell_text)


def join_paragraph_lines(lines: list[str], start: int) -> tuple[str, int]:
    collected: list[str] = []
    i = start
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            break
        if (
            HEADING_RE.match(stripped)
            or stripped == "---"
            or stripped.startswith("> ")
            or stripped.startswith("- ")
            or ORDERED_RE.match(stripped)
            or is_table_block(stripped)
        ):
            break
        collected.append(stripped)
        i += 1
    return " ".join(collected), i


def markdown_to_docx(input_path: Path, output_path: Path) -> None:
    lines = input_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    apply_document_style(doc)

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if not line:
            i += 1
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = min(len(heading_match.group(1)), 3)
            paragraph = doc.add_heading(level=level)
            add_inline_runs(paragraph, heading_match.group(2))
            i += 1
            continue

        if line == "---":
            doc.add_paragraph()
            i += 1
            continue

        if is_table_block(line):
            table_lines: list[str] = []
            while i < len(lines) and is_table_block(lines[i].strip()):
                table_lines.append(lines[i].strip())
                i += 1
            add_table(doc, table_lines)
            continue

        if line.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            add_inline_runs(paragraph, line[2:].strip())
            i += 1
            continue

        ordered_match = ORDERED_RE.match(line)
        if ordered_match:
            paragraph = doc.add_paragraph(style="List Number")
            add_inline_runs(paragraph, ordered_match.group(1).strip())
            i += 1
            continue

        if line.startswith("> "):
            paragraph = doc.add_paragraph(style="Intense Quote")
            add_inline_runs(paragraph, line[2:].strip())
            i += 1
            continue

        text, next_index = join_paragraph_lines(lines, i)
        if text:
            paragraph = doc.add_paragraph()
            add_inline_runs(paragraph, text)
        i = max(next_index, i + 1)

    doc.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a Markdown file to Word (.docx).")
    parser.add_argument("input", type=Path, help="Input markdown file")
    parser.add_argument("-o", "--output", type=Path, help="Output docx file")
    args = parser.parse_args()

    output = args.output or args.input.with_suffix(".docx")
    markdown_to_docx(args.input, output)
    print(f"Exported: {output}")


if __name__ == "__main__":
    main()
