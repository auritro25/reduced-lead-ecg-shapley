// Draft cover letter for Computers in Biology and Medicine. Numbers come from key_numbers.json, like the manuscript.
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, LevelFormat, AlignmentType } = require("docx");
const K = JSON.parse(fs.readFileSync("/home/claude/v81/results/key_numbers.json", "utf8"));
const DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"];
const g = DX.map(d => K[`r2_${d}_diff`]);
const r2lo = Math.min(...g).toFixed(2), r2hi = Math.max(...g).toFixed(2);
for (const [d, l] of [["CRBBB", "V1"], ["CLBBB", "V1"], ["IAVB", "II"]]) if (K[`ex_${d}_top`] !== l) throw new Error(`top lead changed for ${d}`);

const FONT = "Times New Roman", SZ = 22;
const run = (text, o = {}) => new TextRun({ text, font: FONT, size: SZ, ...o });
const P = (parts, o = {}) => new Paragraph({ spacing: { after: 140, line: 264 }, alignment: o.align ?? AlignmentType.JUSTIFIED,
  children: (Array.isArray(parts) ? parts : [parts]).map(x => (typeof x === "string" ? run(x) : x)), ...o.extra });
const B = (text, last = false) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: last ? 160 : 80, line: 264 },
  alignment: AlignmentType.JUSTIFIED, children: [run(text)] });
const L = (text, o = {}) => new Paragraph({ spacing: { after: 0, line: 264 }, children: [run(text, o)] });

const TITLE = "Which leads, not how many: exhaustive Shapley attribution of reduced-lead ECG classification across six held-out sources";
const children = [
  L("[Date]"), new Paragraph({ spacing: { after: 140 }, children: [] }),
  L("The Editor-in-Chief"), L("Computers in Biology and Medicine"), new Paragraph({ spacing: { after: 140 }, children: [] }),
  P("Dear Editor,", { align: AlignmentType.LEFT }),
  P(["On behalf of all authors, I submit the manuscript ", run(`“${TITLE}”`, { italics: true }),
    " for consideration as a research article in ", run("Computers in Biology and Medicine", { italics: true }), "."]),
  P(`Reduced-lead ECG classifiers are usually compared by the number of leads they retain. We asked how much the identity of the retained leads, rather than their number, determines deep-learning performance in ECG sources not seen during training. Using a lead-aware classifier trained with random lead subsets, we evaluated all 255 subsets of the eight independent leads (I, II and V1–V6) in each of six held-out PhysioNet/CinC Challenge sources (87,663 recordings) and three training seeds, and computed exact Shapley values of the area under the precision–recall curve with patient-level bootstrap intervals.`),
  P("The main findings are:", { align: AlignmentType.LEFT }),
  B(`Which leads are present explained more performance variation than how many for all five diagnoses studied (median gain in R² ${r2lo}–${r2hi}).`),
  B("In every training seed, V1 was the most informative lead for both bundle-branch blocks and lead II for first-degree atrioventricular block, matching established diagnostic criteria; for sinus rhythm and premature atrial contractions, leads I and II were nearly interchangeable."),
  B("Gradient-based attribution and zero-filling, commonly used to explain fixed-lead models, diverged from these removal-based Shapley values."),
  B("A silent interaction between robust per-lead scaling and batch normalization disabled 28 of 72 trained checkpoints and mimicked training-seed variability; we show how it was detected and repaired, and we tested the repair by retraining against criteria fixed before the runs.", true),
  P(["We believe the work suits the journal’s readership in biomedical signal processing and explainable machine learning. It builds on recent articles in ",
    run("Computers in Biology and Medicine", { italics: true }),
    " on auditing ECG attributions (Wagner et al., 2024) and on multi-source cross-validation of ECG classifiers (Leinonen et al., 2024), and its recommendations (report exact lead identities, base lead-importance claims on removal-based attribution, and audit normalization statistics before benchmarking) apply directly to reduced-lead and wearable ECG research."]),
  P("All data are publicly available from PhysioNet. Per-source Shapley values, and the AUPRC and AUROC of all 255 lead subsets for every source and seed, are provided as Supplementary Data, and the analysis code will be released with an archived DOI [to be added]. The manuscript is original, has not been published and is not under consideration elsewhere [confirm, and disclose any preprint]. All authors have approved the submission and declare no competing interests [confirm]. The use of generative AI is declared in the manuscript."),
  P("[Optional: suggested reviewers, 3–5 independent experts with institutional e-mail addresses, none a recent co-author or colleague.]", { align: AlignmentType.LEFT }),
  P("Thank you for considering our manuscript.", { align: AlignmentType.LEFT }),
  L("Yours sincerely,"), new Paragraph({ spacing: { after: 280 }, children: [] }),
  L("[Name of corresponding author]"), L("[Department, institution, postal address]"), L("[E-mail; ORCID iD]"),
];
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 500, hanging: 300 } } } }] }] },
  sections: [{ properties: { page: { margin: { top: 1300, bottom: 1200, left: 1300, right: 1300 } } }, children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("/home/claude/v81/out/Cover_letter_DRAFT.docx", b); console.log("cover letter written"); });
