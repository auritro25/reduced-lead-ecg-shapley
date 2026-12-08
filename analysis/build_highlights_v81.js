// Separate Highlights file, as Elsevier requests (3-5 bullets, <= 85 characters each, including spaces).
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, LevelFormat, AlignmentType } = require("docx");
const src = fs.readFileSync("/home/claude/work/build_manuscript_v81.js", "utf8");
const K = JSON.parse(fs.readFileSync("/home/claude/v81/results/key_numbers.json", "utf8"));   // used by highlight templates
const f = (x, d = 2) => (x < 0 ? "\u2212" : "") + Math.abs(x).toFixed(d);
const HIGHLIGHTS = eval(src.match(/const HIGHLIGHTS = (\[[\s\S]*?\]);/)[1]);   // single source of truth: the manuscript builder
HIGHLIGHTS.forEach(h => { if (h.length > 85) throw new Error("too long: " + h); });
const doc = new Document({
  styles: { default: { document: { run: { font: "Times New Roman", size: 24 } } } },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 560, hanging: 360 } } } }] }] },
  sections: [{ children: [
    new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "Highlights", bold: true, size: 28, font: "Times New Roman" })] }),
    ...HIGHLIGHTS.map(h => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 120, line: 360 },
      children: [new TextRun({ text: h, font: "Times New Roman", size: 24 })] })),
  ] }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("/home/claude/v81/out/Highlights.docx", b); console.log(HIGHLIGHTS.map(h => `${h.length}: ${h}`).join("\n")); });
