"""Post-process a docx written by docx-js.

1. Function names inside equations (m:fName runs) are set upright (m:sty="p"),
   so "median" and "MAD" render as operators rather than italic variables.
2. <w:suppressLineNumbers/> is moved to its schema position inside <w:pPr> (docx-js writes it after <w:jc>,
   which the OOXML schema does not allow and which Word may report as unreadable content).
3. Folder entries are dropped from the ZIP (some cloud co-editing services refuse them).
"""
import os
import re
import sys
import zipfile

# children of w:pPr that must precede w:suppressLineNumbers (ECMA-376 CT_PPrBase sequence)
BEFORE = ("pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr")
LEAD = re.compile(r"(<w:(?:%s)\b(?:[^<]*?/>|.*?</w:(?:%s)>))" % ("|".join(BEFORE), "|".join(BEFORE)), re.S)


def fix_ppr(m):
    body = m.group(1)
    if "<w:suppressLineNumbers/>" not in body:
        return m.group(0)
    body = body.replace("<w:suppressLineNumbers/>", "")
    pos = 0
    while True:  # skip over the leading elements that must come first
        mm = LEAD.match(body, pos)
        if not mm:
            break
        pos = mm.end()
    return "<w:pPr>" + body[:pos] + "<w:suppressLineNumbers/>" + body[pos:] + "</w:pPr>"


src = sys.argv[1]
tmp = src + ".tmp"
n = moved = 0
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        if item.filename.endswith("/"):
            continue
        data = zin.read(item.filename)
        if item.filename.startswith("word/") and item.filename.endswith(".xml"):
            s = data.decode("utf-8")
            if item.filename == "word/document.xml":
                n = s.count("<m:fName><m:r><m:t>")
                s = s.replace("<m:fName><m:r><m:t>", '<m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr><m:t>')
            if "<w:suppressLineNumbers/>" in s:
                s2 = re.sub(r"<w:pPr>(.*?)</w:pPr>", fix_ppr, s, flags=re.S)
                moved += s2 != s
                s = s2
            data = s.encode("utf-8")
        zout.writestr(item, data)
os.replace(tmp, src)
print(f"{os.path.basename(src)}: {n} equation function names set upright; {moved} part(s) with line-number suppression reordered")
