// Cover letter for Artificial Intelligence in Medicine. Numbers come from key_numbers.json, like the manuscript.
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
const fx = (x, d = 2) => x.toFixed(d);
const children = [
  L("8 December 2026"), new Paragraph({ spacing: { after: 140 }, children: [] }),
  L("The Editor-in-Chief"), L("Artificial Intelligence in Medicine"), new Paragraph({ spacing: { after: 140 }, children: [] }),
  P("Dear Editor,", { align: AlignmentType.LEFT }),
  P(["I submit the manuscript ", run(`“${TITLE}”`, { italics: true }),
    " for consideration as an original research contribution (methodological paper) in ", run("Artificial Intelligence in Medicine", { italics: true }), "."]),
  P(`Lead importance in ECG deep learning is usually inferred from gradients or occlusion of fixed-lead models, and reduced-lead performance is reported by lead count. The manuscript proposes a removal-based framework for auditing how a model relies on each lead under domain shift. A classifier trained with random lead subsets turns held-out performance into a cooperative game, so every one of the 255 subsets of the eight independent leads can be evaluated and exact Shapley values computed, with patient-level bootstrap intervals, agreement across six held-out PhysioNet/CinC Challenge sources (87,663 recordings) and three training seeds, and a decomposition of performance variation into lead identity and lead count.`),
  P("The main findings are:", { align: AlignmentType.LEFT }),
  B(`Which leads are present explained more performance variation than how many for all five diagnoses studied (median gain in R² ${r2lo}–${r2hi}).`),
  B("In every training seed, V1 was the most informative lead for both bundle-branch blocks and lead II for first-degree atrioventricular block, matching established diagnostic criteria; for sinus rhythm and premature atrial contractions, leads I and II were nearly interchangeable."),
  B("Integrated gradients, gradient × input and zero-filling, applied to the same models, diverged from removal-based Shapley values for bundle-branch blocks and sinus rhythm; leave-one-out and greedy rankings were the least reproducible across sources and seeds."),
  B(`Lead pairs chosen from other sources transferred to unseen sources (mean regret ${fx(K["sel_Shapley_k2_regret_mean"], 3)} AUPRC), whereas the fixed Challenge pair I, II lost ${fx(K.sel_fixed_k2_CLBBB_regret_mean)} AUPRC on average for left bundle-branch block.`),
  B("A silent interaction between robust per-lead scaling and batch normalization disabled 28 of 72 trained checkpoints and mimicked training-seed variability; I show how it was detected and repaired, and tested the repair by retraining against criteria fixed before the runs.", true),
  P("The work addresses both of the journal's criteria. Its methodological contribution lies in AI: exact, removal-based attribution with uncertainty for models that accept any input subset, a direct comparison with the attribution and ranking methods in current use, and a functional audit for silent normalization failures. Its medical relevance lies in reduced-lead and wearable electrocardiography, where it shows which leads matter for each diagnosis, how this relates to diagnostic criteria, and when convention-based lead sets fail."),
  P("All data are publicly available from PhysioNet. Per-source Shapley values, and the AUPRC and AUROC of all 255 lead subsets for every source and seed, are provided as Supplementary Data, and the code is available on GitHub and archived on Zenodo (https://doi.org/10.5281/zenodo.24947038). The manuscript is original, has not been published and is not under consideration elsewhere, and it has not been posted as a preprint. I am the sole author and declare no competing interests. The use of generative AI is declared in the manuscript."),
  P("Thank you for considering my manuscript.", { align: AlignmentType.LEFT }),
  L("Yours sincerely,"), new Paragraph({ spacing: { after: 280 }, children: [] }),
  L("A.A.M Miad Islam"), L("Department of Computer Science and Engineering, BRAC University, Dhaka, Bangladesh"), L("BRAC University, Kha 224, Bir Uttam Rafiqul Islam Avenue, Merul Badda, Dhaka 1212, Bangladesh"), L("aam.miad.islam@g.bracu.ac.bd; ORCID https://orcid.org/0009-0009-8313-3653"),
];
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 500, hanging: 300 } } } }] }] },
  sections: [{ properties: { page: { margin: { top: 1000, bottom: 900, left: 1250, right: 1250 } } }, children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("/home/claude/v81/out/Cover_letter_DRAFT.docx", b); console.log("cover letter written"); });
