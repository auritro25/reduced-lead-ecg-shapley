// Shared helpers for building the V8 manuscript and supplement with docx-js.
const fs = require("fs");
const docx = require("docx");
const { Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle, ImageRun,
  AlignmentType, VerticalAlign } = docx;

const FONT = "Times New Roman";
const BODY = 24;          // 12 pt
const SMALL = 18;         // 9 pt (tables)
const CONTENT_W = 9026;   // A4 with 1-inch margins, DXA

// ---------------------------------------------------------------- citations
function makeCiter(refdb) {
  const order = [];
  function num(key) {
    if (!refdb[key]) throw new Error("Unknown reference key: " + key);
    let i = order.indexOf(key);
    if (i < 0) { order.push(key); i = order.length - 1; }
    return i + 1;
  }
  function fmt(nums) {
    nums = [...new Set(nums)].sort((a, b) => a - b);
    const parts = []; let s = 0;
    while (s < nums.length) {
      let e = s;
      while (e + 1 < nums.length && nums[e + 1] === nums[e] + 1) e++;
      if (e - s >= 2) parts.push(`${nums[s]}–${nums[e]}`);
      else for (let k = s; k <= e; k++) parts.push(String(nums[k]));
      s = e + 1;
    }
    return "[" + parts.join(",") + "]";
  }
  function process(text) {
    return text.replace(/\{\{([^}]+)\}\}/g, (_, keys) => fmt(keys.split(",").map(k => num(k.trim()))));
  }
  return { process, order };
}

// ---------------------------------------------------------------- inline markup -> runs
// **bold**  *italic*  ^{sup}  _{sub}
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]*\}|_\{[^}]*\})/g;
  let last = 0, m;
  const push = (t, extra = {}) => { if (t.length) out.push(new TextRun({ text: t, font: FONT, size: base.size || BODY, ...base, ...extra })); };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index));
    const tok = m[0];
    if (tok.startsWith("**")) push(tok.slice(2, -2), { bold: true });
    else if (tok.startsWith("^{") || tok.startsWith("_{")) {
      const extra = tok.startsWith("^{") ? { superScript: true } : { subScript: true };
      // inner text may mix italic (*x*) and upright segments, e.g. _{*t*−1}
      tok.slice(2, -1).split(/(\*[^*]+\*)/).forEach(seg => {
        if (!seg) return;
        if (/^\*[^*]+\*$/.test(seg)) push(seg.slice(1, -1), { ...extra, italics: true });
        else push(seg, extra);
      });
    }
    else push(tok.slice(1, -1), { italics: true });
    last = m.index + tok.length;
  }
  push(text.slice(last));
  return out;
}

function para(text, opts = {}) {
  const { size, bold, italics, align, spacingAfter = 120, spacingBefore = 0, line = 360, indentFirst, keepNext, keepLines, indent } = opts;
  return new Paragraph({
    alignment: align || AlignmentType.LEFT,
    spacing: { before: spacingBefore, after: spacingAfter, line },
    indent: indentFirst ? { firstLine: indentFirst } : indent,
    keepNext: !!keepNext,
    keepLines: !!keepLines,
    children: runs(text, { size: size || BODY, bold, italics }),
  });
}

function heading(text, level = 1) {
  const size = level === 1 ? 26 : 24;
  return new Paragraph({
    spacing: { before: level === 1 ? 360 : 240, after: 120, line: 360 },
    keepNext: true,
    children: [new TextRun({ text, font: FONT, size, bold: true, italics: level === 3 })],
  });
}

// ---------------------------------------------------------------- tables (three-line academic style)
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
// A cell spec is a string, or { text, span, bold, italics, align, rule } where rule draws a thin line under the cell.
const THIN = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
function cell(text, width, { bold = false, italics = false, top = false, bottom = false, thinBottom = false,
  align = AlignmentType.LEFT, shade, size = SMALL, margin = 70, span = 1, keepNext = false } = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    columnSpan: span > 1 ? span : undefined,
    borders: { top: top ? RULE : NONE, bottom: bottom ? RULE : (thinBottom ? THIN : NONE), left: NONE, right: NONE },
    margins: { top: 35, bottom: 35, left: margin, right: margin },
    verticalAlign: VerticalAlign.CENTER,
    shading: shade ? { type: docx.ShadingType.CLEAR, color: "auto", fill: shade } : undefined,
    children: [new Paragraph({ alignment: align, spacing: { before: 0, after: 0, line: 240 }, keepNext,
      children: runs(String(text), { size, bold, italics }) })],
  });
}
// Tables of up to 25 body rows are kept on one page and with their note (keepNext on every cell paragraph).
function table(header, rows, widths, { firstColLeft = true, size = SMALL, margin = 70, keep } = {}) {
  const keepNext = keep ?? rows.length <= 25;
  const total = widths.reduce((a, b) => a + b, 0);
  const hdr = Array.isArray(header[0]) ? header : [header];
  const norm = (c) => (typeof c === "object" && c !== null ? c : { text: c });
  const build = (cells, isHeader, isFirst, isLast) => {
    let col = 0;
    return cells.map((c0) => {
      const c = norm(c0), span = c.span || 1;
      const w = widths.slice(col, col + span).reduce((a, b) => a + b, 0);
      const left = col === 0 && firstColLeft;
      col += span;
      return cell(c.text, w, { bold: c.bold ?? isHeader, italics: c.italics, top: isHeader && isFirst, bottom: isLast,
        thinBottom: !!c.rule, align: c.align || (left ? AlignmentType.LEFT : AlignmentType.CENTER), size, margin, span, keepNext });
    });
  };
  const trs = [];
  hdr.forEach((h, hi) => trs.push(new TableRow({ tableHeader: true, cantSplit: true, children: build(h, true, hi === 0, hi === hdr.length - 1) })));
  rows.forEach((r, ri) => trs.push(new TableRow({ cantSplit: true, children: build(r, false, false, ri === rows.length - 1) })));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: trs });
}
function tableTitle(text) { return para(text, { size: 22, spacingBefore: 240, spacingAfter: 80, line: 276, keepNext: true }); }
function tableNote(text) { return para(text, { size: SMALL, spacingBefore: 60, spacingAfter: 240, line: 240, keepLines: true }); }

// ---------------------------------------------------------------- figures
function pngSize(path) {
  const b = fs.readFileSync(path);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(path, widthPx, caption) {
  const { w, h } = pngSize(path);
  const height = Math.round(widthPx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: widthPx, height } })] }),
    para(caption, { size: 20, spacingAfter: 240, line: 276, keepLines: true }),
  ];
}

// ---------------------------------------------------------------- number formatting
const f = (x, d = 2) => {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const r = Math.round(x * 10 ** d) / 10 ** d;           // round half away from zero on the decimal value
  const s = (Math.abs(r) < 10 ** -d / 2 ? 0 : r).toFixed(d);
  return s.startsWith("-") ? "−" + s.slice(1) : s;
};
const ci = (a, d = 2) => `${f(a[0], d)}–${f(a[1], d)}`;
const ciB = (a, d = 2) => (a[0] < 0 ? `${f(a[0], d)} to ${f(a[1], d)}` : ci(a, d));
function sci(x, d = 1) {
  const e = Math.floor(Math.log10(Math.abs(x)));
  let m = x / 10 ** e;
  let mm = Number(m.toFixed(d));
  let ee = e;
  if (mm >= 10) { mm = mm / 10; ee += 1; }
  return `${mm.toFixed(d)} × 10^{${ee < 0 ? "−" + (-ee) : ee}}`;
}
const pct = (x, d = 1) => f(100 * x, d);
const int = (x) => Math.round(x).toLocaleString("en-US");

function wordCount(texts) {
  return texts.map(t => t.replace(/\{\{[^}]+\}\}/g, "").replace(/[*^_{}]/g, " ").split(/\s+/).filter(w => /[A-Za-z0-9]/.test(w)).length)
    .reduce((a, b) => a + b, 0);
}

module.exports = { docx, FONT, BODY, SMALL, CONTENT_W, makeCiter, runs, para, heading, cell, table, tableTitle, tableNote,
  figure, f, ci, ciB, sci, pct, int, wordCount };
