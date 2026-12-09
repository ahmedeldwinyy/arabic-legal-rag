"""Rebuild the corpus text from the source PDF.

This is the step that was missing from the repository: nothing here produced the
"# صفحة N" page markers or the re-ordered Arabic that segment.py reads.

What it does
------------
The PDF is the Official Gazette printing of Law 67/2016. PyMuPDF returns the
glyph runs of each line in visual order, so Arabic-Indic numerals, brackets and
sentence-final full stops come back on the wrong side of the Arabic run. This
script extracts each page, drops the gazette masthead and the page number,
re-orders those runs back to logical order, and writes one page marker before
each page's lines.

Usage
-----
    python rebuild_corpus.py            # regenerate and compare with the committed text
    python rebuild_corpus.py --write    # overwrite data/processed/vat_law_67_2016_raw.txt

The committed text stays canonical. The comparison report says exactly how much
of it this script reproduces, so the gap is visible instead of assumed.
"""

import hashlib
import re
import sys
from pathlib import Path

import pymupdf

PDF = Path("data/pdf/vat_law_67_2016.pdf")
OUTPUT = Path("data/processed/vat_law_67_2016_raw.txt")

MARKS = "\u064B-\u0652\u0670"
NUM_TOKEN = r"[٠-٩]+(?:[/\.\-][٠-٩]+)*"
MASTHEAD = re.compile(r"الجريدة الرسمية")
PAGE_NUMBER = re.compile(r"^[٠-٩]{1,3}$")
BRACKET_GROUP = re.compile(r"\)\s*([^()]*?)\s*\(")


def reverse_digits(text):
    return "".join(reversed(text))


def reverse_number_groups(text):
    return re.sub(NUM_TOKEN, lambda m: reverse_digits(m.group(0)), text)


def fix_line(line):
    """Put one visual-order line back into logical order."""
    line = " ".join(line.split())

    # A vowel mark is stored before the letter it belongs to, with a space:
    # "يعم ُل" -> "يعملُ", "وفق ًا" -> "وفقاً".
    line = re.sub(rf"\s([{MARKS}]+)(\S)", lambda m: m.group(2) + m.group(1), line)

    # A full stop at the visual start belongs at the logical end.
    trailing = ""
    match = re.match(r"^((?:\.\s*)+)(.*)$", line)
    if match:
        trailing = match.group(1).strip()
        line = match.group(2).strip()

    # A number at the visual start belongs at the logical end.
    leading_number = ""
    match = re.match(rf"^({NUM_TOKEN})\s+(\S.*)$", line)
    if match and not re.match(r"^[٠-٩]+ - ", line):
        leading_number = match.group(1)
        line = match.group(2).strip()

    # List numbering: "text - ٣٤" and "text ٣٤ -" both mean "٤٣ - text".
    match = re.match(r"^(.*?)\s*-\s*([٠-٩]+)\s*$", line)
    if match:
        line = f"{reverse_digits(match.group(2))} - {match.group(1).strip()}"
    else:
        match = re.match(r"^(.*?)\s+([٠-٩]+)\s*-\s*$", line)
        if match:
            line = f"{reverse_digits(match.group(2))} - {match.group(1).strip()}"

    # ")X(" is a bracket pair read in visual order: the text after it belongs
    # before the text it sits in, and the pair itself is "(X)".
    match = BRACKET_GROUP.search(line)
    if match:
        before = line[: match.start()].strip()
        after = line[match.end():].strip()
        inner = reverse_number_groups(match.group(1).strip())
        if not before and not after:
            line = f"( {inner} )"
        elif not after:
            line = f"({inner}) {before}"
        else:
            line = f"{after} ( {inner} ) {before}".strip()

    # A full stop left over from the list-number rewrite goes to the end.
    match = re.match(r"^([٠-٩]+ - )\.\s*(.*)$", line)
    if match:
        line = match.group(1) + match.group(2).strip()
        trailing = (trailing + " .").strip()

    if leading_number:
        line = f"{line} {reverse_number_groups(leading_number)}"
    if trailing:
        line = f"{line} {trailing}"

    return " ".join(line.split())


def rebuild():
    document = pymupdf.open(PDF)
    lines = []

    for page_number, page in enumerate(document, start=1):
        lines.append(f"# صفحة {page_number}")
        for raw_line in page.get_text().splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            if PAGE_NUMBER.match(stripped):
                continue
            if MASTHEAD.search(stripped) and "العدد" in stripped:
                continue
            if page_number == 2 and "قانون رقم" in stripped:
                continue
            lines.append(fix_line(stripped))

    return "\n".join(lines) + "\n", document.page_count


def main():
    text, page_count = rebuild()
    digest = hashlib.sha256(PDF.read_bytes()).hexdigest()
    print(f"Source PDF: {PDF}")
    print(f"Pages: {page_count}")
    print(f"PDF sha256: {digest}")

    if "--write" in sys.argv:
        OUTPUT.write_text(text, encoding="utf-8")
        print(f"Wrote {OUTPUT}")
        return 0

    committed = OUTPUT.read_text(encoding="utf-8")
    rebuilt_pages = page_map(text)
    committed_pages = page_map(committed)
    same = total = 0
    for number, committed_lines in committed_pages.items():
        rebuilt_lines = rebuilt_pages.get(number, [])
        total += len(committed_lines)
        same += sum(
            1 for a, b in zip(rebuilt_lines, committed_lines) if a == b
        )

    print(f"Committed lines: {total}")
    print(f"Lines reproduced byte for byte: {same}/{total} ({same / total:.1%})")
    print("Nothing written. Use --write to overwrite the committed text.")
    return 0


def page_map(text):
    parts = re.split(r"(?m)^# صفحة (\d+)\s*$", text)
    return {
        int(parts[i]): [l for l in parts[i + 1].splitlines() if l.strip()]
        for i in range(1, len(parts), 2)
    }


if __name__ == "__main__":
    raise SystemExit(main())
