// TRIPOD+AI checklist (Collins et al., BMJ 2024;385:e078378) completed for this study. Item wording is paraphrased.
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle, PageOrientation } = require("docx");
const FONT = "Times New Roman";
const R = (t, o = {}) => new TextRun({ text: t, font: FONT, size: o.size || 18, bold: o.bold, italics: o.italics });
const P = (t, o = {}) => new Paragraph({ spacing: { after: o.after ?? 0 }, keepNext: o.keepNext, children: [R(t, o)] });
const W = [900, 2300, 5400, 5358];
const thin = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const cell = (t, w, o = {}) => new TableCell({ width: { size: w, type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 70, right: 70 },
  borders: { top: thin, bottom: thin, left: thin, right: thin }, shading: o.head ? { fill: "E8E8E8", type: "clear", color: "auto" } : undefined,
  children: [new Paragraph({ children: [R(t, { bold: o.head || o.sec, size: 18 })] })] });
const ITEMS = [
  ["TITLE"],
  ["1", "Title", "Identify the study as developing or evaluating a prediction model, with target population and outcome.", "Title page: reduced-lead ECG classification evaluated in six held-out sources. The study develops a multi-label diagnostic classifier and evaluates the contribution of each lead."],
  ["ABSTRACT"],
  ["2", "Abstract", "Follow the TRIPOD+AI for Abstracts checklist.", "Abstract (structured: background, methods, results with uncertainty, conclusions)."],
  ["INTRODUCTION"],
  ["3a", "Background", "Healthcare context (diagnostic or prognostic), rationale, existing models.", "Section 1, paragraphs 1–3 (diagnostic; reduced-lead and wearable ECG; prior lead-selection and attribution work)."],
  ["3b", "", "Target population, intended purpose in the care pathway, intended users.", "Section 1, paragraph 1. The model is a research instrument for attributing performance to leads, not a clinical tool; intended users are researchers and designers of reduced-lead devices."],
  ["3c", "", "Known health inequalities between sociodemographic groups.", "Not assessed; see item 14 and Section 5."],
  ["4", "Objectives", "Whether the study develops, evaluates or both.", "Section 1 (contributions); Section 2.1: development on five sources and evaluation on the held-out sixth, in each of six folds."],
  ["METHODS"],
  ["5a", "Data", "Data sources, reasons for use, representativeness.", "Section 2.1, Table 1 (six public PhysioNet/CinC Challenge 2021 sources from China, Germany and the USA)."],
  ["5b", "", "Dates of data collection, accrual, follow-up.", "Recording dates are not part of the public release; see the source references in Section 2.1. No follow-up (diagnostic, cross-sectional labels)."],
  ["6a", "Participants", "Setting, number and location of centres.", "Section 2.1, Table 1 (six sources; institutions described in the source references)."],
  ["6b", "", "Eligibility criteria.", "Section 2.1: all recordings of the six sources; lead analyses restricted to five diagnoses present in every test source; cells with < 50 positives excluded (threshold fixed in advance)."],
  ["6c", "", "Treatments received and how handled.", "Not applicable (retrospective diagnostic ECG labels)."],
  ["7", "Data preparation", "Preprocessing and quality checks.", "Sections 2.2, 2.5 and 2.6; Supplementary Methods S1 and S5 (resampling, truncation, robust scaling, cache scan for extreme and constant leads, corrected preprocessing)."],
  ["8a", "Outcome", "Outcome definition, how and when assessed.", "Section 2.1: SNOMED CT labels assigned by the source institutions, mapped to the 26 scored Challenge classes with the Challenge equivalence merges."],
  ["8b", "", "Qualifications of outcome assessors (if subjective).", "Labels come from the source institutions; assessor details are given in the source publications, not in the release."],
  ["8c", "", "Blinding of outcome assessment.", "Not reported by the sources; labels were assigned before and independently of this study."],
  ["9a", "Predictors", "Choice of initial predictors and pre-selection.", "Sections 2.2–2.3: raw signals of the available leads; no hand-crafted features or pre-selection."],
  ["9b", "", "Definition and measurement of predictors.", "Section 2.1 (500 Hz recordings) and Section 2.2 (resampled to 250 Hz, 10 s, per-lead robust scaling)."],
  ["9c", "", "Qualifications of predictor assessors (if subjective).", "Not applicable (automated signals)."],
  ["10", "Sample size", "How study size was determined.", "All available recordings were used (no formal calculation); positives per held-out source and diagnosis are in Table 1; cells with < 50 positives were excluded."],
  ["11", "Missing data", "Handling of missing data.", "Missing leads are part of the design (random lead subsets in training; Sections 2.3–2.4); constant and extreme leads (Section 3.1, Section 2.6); missing patient identifiers outside PTB-XL (Section 2.1)."],
  ["12a", "Analytical methods", "Use of data, including partitioning.", "Section 2.1: leave-one-source-out folds; patient-level (PTB-XL) or recording-level stratified 10% validation split within training sources."],
  ["12b", "", "Handling of predictors (transformation, standardisation).", "Section 2.2 (Eq. 1) and Section 2.6."],
  ["12c", "", "Model type, building steps, hyperparameters, internal validation.", "Sections 2.3–2.4; Supplementary Methods S1 (training objectives). No hyperparameter tuning on held-out sources; epoch selected on the validation split."],
  ["12d", "", "Heterogeneity across clusters (e.g., hospitals).", "Sections 2.8–2.9: per-source estimates, Kendall's W across sources, leave-one-source-out sensitivity of pooled results."],
  ["12e", "", "Performance measures, plots, model comparisons.", "Sections 2.7–2.11: AUPRC (primary) and AUROC; exact Shapley values; R² comparison of lead count and identity; comparison with gradient, occlusion and simpler rankings."],
  ["12f", "", "Model updating arising from evaluation.", "Section 2.5: re-estimation of BatchNorm statistics on validation data (weights unchanged); Section 2.6: retraining with corrected preprocessing."],
  ["12g", "", "How predictions were calculated for evaluation.", "Sections 2.3 and 2.7–2.8: sigmoid probabilities from the model given only the leads in each subset."],
  ["13", "Class imbalance", "Methods for class imbalance and recalibration.", "None: unweighted binary cross-entropy (Section 2.4); threshold-free metrics (AUPRC with prevalence as the reference)."],
  ["14", "Fairness", "Approaches to model fairness.", "Not assessed: sociodemographic subgroups were not analysed. Stated as a limitation (Section 5)."],
  ["15", "Model output", "Output and thresholds.", "Probabilities for 26 classes (Section 2.3); no decision thresholds were used."],
  ["16", "Training vs evaluation", "Differences between development and evaluation data.", "Section 2.1 and Table 1 (different sources, devices, labelling practices and prevalences); Section 4.3."],
  ["17", "Ethics", "Ethics approval and consent.", "Ethics statement: public, de-identified data; no new data collected; no ethics approval required."],
  ["OPEN SCIENCE"],
  ["18a", "Funding", "Funding source and role of funders.", "Funding statement: no specific grant."],
  ["18b", "Conflicts of interest", "Declarations for all authors.", "Declaration of competing interest: none."],
  ["18c", "Protocol", "Where the protocol can be accessed.", "No protocol was prepared. Criteria for the confirmatory analyses (Sections 2.6 and 2.8) were fixed before those runs."],
  ["18d", "Registration", "Registration details.", "Not registered."],
  ["18e", "Data sharing", "Data availability.", "Data availability statement (PhysioNet); Supplementary Data 1 and 2."],
  ["18f", "Code sharing", "Code availability.", "Code availability statement (GitHub repository archived on Zenodo)."],
  ["19", "Patient and public involvement", "Patient and public involvement.", "None."],
  ["RESULTS"],
  ["20a", "Participants", "Participant flow, numbers with and without outcome.", "Table 1 (recordings and positives per held-out source); Section 2.1 (excluded sources and cells)."],
  ["20b", "", "Characteristics overall and by source; demographic groups.", "Table 1 (by source). Demographic characteristics were not analysed."],
  ["20c", "", "Comparison of evaluation and development data distributions.", "Table 1 (prevalence by source); Section 4.3."],
  ["21", "Model development", "Participants and outcome events in each analysis.", "Table 1; Supplementary Data 2 (positives and prevalence for every source and diagnosis)."],
  ["22", "Model specification", "Full model details and access.", "Sections 2.3–2.4; code released (Code availability). Trained weights are not part of the release."],
  ["23a", "Model performance", "Performance with confidence intervals, including subgroups.", "Tables 2–5; Sections 3.4–3.9; patient-level bootstrap 95% intervals; Supplementary Tables S7–S20 and Data 1."],
  ["23b", "", "Heterogeneity in performance across clusters.", "Section 3.6, Table 3 (agreement across sources), Supplementary Fig. S2 and Tables S12–S13."],
  ["24", "Model updating", "Results of model updating.", "Sections 3.2–3.3; Supplementary Tables S5–S8."],
  ["DISCUSSION"],
  ["25", "Interpretation", "Overall interpretation, including fairness, in light of previous studies.", "Sections 4.1–4.5."],
  ["26", "Limitations", "Limitations and effects on bias, uncertainty and generalisability.", "Section 5."],
  ["27a", "Usability in context", "Handling poor-quality or unavailable input data at implementation.", "Section 4.5 (checks for flat and extreme leads; treating flat leads as missing); the model accepts any subset of leads."],
  ["27b", "", "User requirements and expertise.", "Not applicable: research instrument, not intended for clinical use."],
  ["27c", "", "Next steps for research.", "Sections 5 and 6."],
];
const rows = [new TableRow({ tableHeader: true, children: [cell("Item", W[0], { head: true }), cell("Topic", W[1], { head: true }), cell("Recommendation (paraphrased)", W[2], { head: true }), cell("Where reported / how addressed", W[3], { head: true })] })];
ITEMS.forEach(it => {
  if (it.length === 1) rows.push(new TableRow({ children: [new TableCell({ columnSpan: 4, width: { size: W.reduce((a, b) => a + b), type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 70, right: 70 },
    borders: { top: thin, bottom: thin, left: thin, right: thin }, shading: { fill: "F4F4F4", type: "clear", color: "auto" }, children: [new Paragraph({ children: [R(it[0], { bold: true })] })] })] }));
  else rows.push(new TableRow({ cantSplit: true, children: it.map((t, i) => cell(t, W[i])) }));
});
const doc = new Document({
  styles: { default: { document: { run: { font: FONT, size: 18 } } } },
  sections: [{ properties: { page: { size: { orientation: PageOrientation.LANDSCAPE }, margin: { top: 900, bottom: 900, left: 900, right: 900 } } }, children: [
    P("TRIPOD+AI checklist", { bold: true, size: 28, after: 80 }),
    P("Which leads, not how many: exhaustive Shapley attribution of reduced-lead ECG classification across six held-out sources", { italics: true, size: 20, after: 80 }),
    P("Checklist from Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement. BMJ 2024;385:e078378. Recommendations are paraphrased; section, table and figure numbers refer to the manuscript and its supplementary material.", { size: 18, after: 160 }),
    new Table({ width: { size: W.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: W, rows }),
  ] }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync("/home/claude/v81/out/TRIPOD-AI_checklist.docx", b); console.log("TRIPOD+AI checklist written:", ITEMS.filter(i => i.length > 1).length, "items"); });
