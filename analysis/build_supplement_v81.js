// Builds ECG_V8_Supplementary.docx. Every number comes from /home/claude/v8/results.
const fs = require("fs");
const H = require("./docx_helpers.js");
const { docx, para, heading, table, tableTitle, tableNote, figure, f, ci, ciB, sci, pct, int } = H;
const { Document, Packer, Paragraph, TextRun, AlignmentType, Footer, PageNumber, PageBreak } = docx;

const RES = "/home/claude/v81/results", FIG = "/home/claude/v81/figures";
const K = JSON.parse(fs.readFileSync(`${RES}/key_numbers.json`, "utf8"));
function csv(path) {
  const lines = fs.readFileSync(path, "utf8").trim().split(/\r?\n/);
  const parse = (l) => { const out = []; let cur = "", q = false;
    for (const c of l) { if (c === '"') q = !q; else if (c === "," && !q) { out.push(cur); cur = ""; } else cur += c; }
    out.push(cur); return out; };
  const hdr = parse(lines[0]);
  return lines.slice(1).map(l => { const v = parse(l); const o = {}; hdr.forEach((h, i) => { const x = v[i]; o[h] = (x !== "" && !isNaN(x)) ? Number(x) : x; }); return o; });
}
const DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"];
const B8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"];
const SRC = { chapman_shaoxing: "Chapman–Shaoxing", cpsc2018: "CPSC 2018", cpsc_extra: "CPSC Extra", georgia: "Georgia", ningbo: "Ningbo", ptbxl: "PTB-XL" };
const FOLDS = Object.keys(SRC);
const OBJ = { erm: "ERM", domain: "DomainDRO", lead: "LeadDRO", joint: "JointDRO" };
const EXCL = new Set(["NSR|cpsc_extra", "CLBBB|cpsc_extra"]);
const bnv = (x) => (x >= 1000 ? sci(x) : f(x, 1));
const small = (x) => (x < 0.001 ? sci(x) : f(x, 4));

const out = [];
const P = (t, o) => out.push(para(t, o));
const h1 = (t) => out.push(heading(t, 1)), h2 = (t) => out.push(heading(t, 2));
const pb = () => out.push(new Paragraph({ children: [new PageBreak()] }));

// ================================================================= front
out.push(new Paragraph({ spacing: { after: 200, line: 360 }, children: [new TextRun({ text: "Supplementary material", font: H.FONT, size: 32, bold: true })] }));
P("**Which leads, not how many: exhaustive Shapley attribution of reduced-lead ECG classification across six held-out sources**");
P("A.A.M Miad Islam");
h2("Contents");
[
  "Supplementary Methods S1. Checkpoint audit, cache scan and re-estimation of BatchNorm statistics",
  "Supplementary Methods S2. Variance partition of the fixed suite of 27 lead sets",
  "Supplementary Methods S3. Patient-level bootstrap with weighted average precision",
  "Supplementary Methods S4. Shapley interaction index, regression models and agreement statistics",
  "Supplementary Methods S5. Retraining with corrected preprocessing",
  "Supplementary Methods S6. Gradient-based and occlusion attribution",
  "Supplementary Methods S7. Comparison of lead rankings and transfer of lead selection",
  "Supplementary Table S1. The fixed suite of 27 lead sets",
  "Supplementary Table S2. Functional audit of all 72 checkpoints and of four pilot runs",
  "Supplementary Table S3. Extreme normalized values in the signal cache, by source and by fold",
  "Supplementary Table S4. Clipped versus unclipped re-estimation of BatchNorm statistics (six ERM checkpoints)",
  "Supplementary Table S5. Re-estimation of BatchNorm statistics for all 18 ERM checkpoints",
  "Supplementary Table S6. Full-12 test AUPRC before and after repair, by source and diagnosis",
  "Supplementary Table S7. Retraining with corrected preprocessing versus repaired checkpoints: summary over folds",
  "Supplementary Table S8. Retraining with corrected preprocessing versus repaired checkpoints, by fold and diagnosis",
  "Supplementary Table S9. Ranking agreement and variance partition on the fixed suite of 27 lead sets, before and after repair",
  "Supplementary Table S10. All seven variance components before and after repair",
  "Supplementary Table S11. Lead count versus lead presence: R^{2} by source and diagnosis",
  "Supplementary Table S12. Shapley values by held-out source",
  "Supplementary Table S13. Stability of Shapley attribution across training seeds, by source",
  "Supplementary Table S14. Pairwise Shapley interaction indices",
  "Supplementary Table S15. Gradient-based lead attribution compared with Shapley values",
  "Supplementary Table S16. Leave-one-lead-out AUPRC loss: removed versus zero-filled leads",
  "Supplementary Table S17. Lead attribution with AUROC instead of AUPRC",
  "Supplementary Table S18. Agreement of four lead rankings across sources and seeds, by diagnosis",
  "Supplementary Table S19. Best lead subsets of each size on pooled data",
  "Supplementary Table S20. Regret of lead selection transferred to the held-out source, by diagnosis",
  "Supplementary Fig. S1. Validation curves of all 72 training runs",
  "Supplementary Fig. S2. Shapley shares by held-out source",
  "Supplementary Data 1 and 2 (separate CSV files)",
].forEach(t => out.push(para(t, { spacingAfter: 40, line: 276 })));
pb();

// ================================================================= METHODS
h1("Supplementary Methods");
h2("S1. Checkpoint audit, cache scan and re-estimation of BatchNorm statistics");
P(`**Training objectives.** The 72-run programme crossed six leave-one-source-out folds, three seeds (42, 123, 2026) and four objectives: empirical risk minimization (ERM) and three group distributionally robust objectives, in which the loss of the worst-performing group is up-weighted during training {{sagawa}}. Groups were defined by training source (DomainDRO), by the number of available leads in seven groups (1, 2, 3–4, 5–6, 7–9, 10–11 and 12 leads; LeadDRO), or by both (JointDRO). All objectives shared the data pipeline, model, optimizer and schedule described in the main text. Only ERM checkpoints were repaired and analysed further; the group-robust checkpoints enter only the audit below.`.replace("{{sagawa}}", "[Sagawa et al., 2020]"));
P(`**Functional checks.** For each run we read the validation macro-AUPRC of every epoch from the saved training history, and for the selected checkpoint we recorded (i) the largest running variance across all channels of the ${K.n_bn_layers} BatchNorm layers; (ii) the median, over the 26 classes, of the standard deviation of predicted probabilities across test recordings with all 12 leads; and (iii) the mean full-12 test AUROC over the five diagnoses analysed in the main text. We also read the macro-AUPRC that the training loop had recorded on the training batches, where BatchNorm uses mini-batch statistics (Supplementary Table S2c). Four earlier pilot runs of the same preprocessing pipeline (Supplementary Table S2b) were checked in the same way.`);
P(`**Cache scan.** The normalized cache (${int(K.n_records)} recordings × 12 leads × 2,500 samples, single precision) was scanned once, without labels. For every lead of every recording we recorded the largest absolute normalized value and whether the lead was exactly constant. Supplementary Table S3 summarizes these values by source, and the number of affected recordings (at least one lead above 10^{3}) in the training, validation and test sets of each fold.`);
P(`**Re-estimation.** For each checkpoint, all BatchNorm layers were reset (running mean 0, running variance 1) and their momentum was set to none, so that running statistics accumulate as cumulative, equally weighted averages over all re-estimation batches. The model was otherwise kept in inference mode (dropout off), only the BatchNorm layers were switched to training mode, and no gradients were computed, so no learned parameter changed. Four hundred training mini-batches of 16 recordings were passed through the network with random lead subsets drawn as in training, and every input was clipped to ±200 normalized units. The same clip was applied in all subsequent evaluations. Validation macro-AUPRC (all 12 leads) was then recomputed. In the pilot comparison (Supplementary Table S4), the same procedure was also run without clipping.`);
P(`**Choice of the clip level.** The clip was set from the label-free cache scan: 200 lies above the largest per-lead maximum in Chapman–Shaoxing (the only source without extreme values; ${f(K.scan_chapman_max, 0)}) and about three times the 99th percentile of per-lead maxima in every source (${f(K.scan_p99_lo, 0)}–${f(K.scan_p99_hi, 0)}), so typical QRS complexes are unaffected while the extreme values (up to ${sci(K.scan_global_max)}) are bounded. Clipping altered ${int(K.clip_leads_gt_200)} leads in ${int(K.clip_records_gt_200)} recordings.`);

h2("S2. Variance partition of the fixed suite of 27 lead sets");
P("For each diagnosis, let *y*_{*skm*} be AUPRC retention (AUPRC with lead set *m* divided by AUPRC with all 12 leads, same source and seed) for source *s* (*S* sources), seed *k* (*K* = 3) and incomplete lead set *m* (*M* = 26), and let *c*(*m*) be the number of leads in set *m*. Seeds are nested within sources because seed labels carry no meaning across folds. Dots denote averages: ȳ is the grand mean, ȳ_{*s*} the source mean, ȳ_{*m*} the lead-set mean, ȳ_{*s·m*} the source × lead-set mean over seeds, and ȳ_{*sk·*} the source × seed mean over lead sets. Let c̄_{*m*} be the average of ȳ_{*m′*} over the lead sets *m′* with *c*(*m′*) = *c*(*m*), let *e*_{*sm*} = ȳ_{*s·m*} − ȳ_{*s*} − ȳ_{*m*} + ȳ be the source × lead-set interaction, and let ē_{*sm*} be the average of *e*_{*sm′*} over lead sets with the same count as *m*. The total sum of squares Σ(*y*_{*skm*} − ȳ)^{2} then divides exactly into seven components:");
[
  "Source: *KM* Σ_{*s*} (ȳ_{*s*} − ȳ)^{2}",
  "Lead count: *SK* Σ_{*m*} (c̄_{*m*} − ȳ)^{2}",
  "Lead identity within count: *SK* Σ_{*m*} (ȳ_{*m*} − c̄_{*m*})^{2}",
  "Source × count: *K* Σ_{*s,m*} ē_{*sm*}^{2}",
  "Source × identity: *K* Σ_{*s,m*} (*e*_{*sm*} − ē_{*sm*})^{2}",
  "Seed offset within source: *M* Σ_{*s,k*} (ȳ_{*sk·*} − ȳ_{*s*})^{2}",
  "Seed × lead set: Σ_{*s,k,m*} (*y*_{*skm*} − ȳ_{*s·m*} − ȳ_{*sk·*} + ȳ_{*s*})^{2}",
].forEach(t => out.push(para(t, { indent: { left: 560 }, spacingAfter: 40, line: 276 })));
P("Each component is reported as a percentage of the total. The seven percentages sum to 100% for every diagnosis and version (checked numerically). Seed-related variation in the main text is the sum of the last two components. Ranking agreement used AUPRC centred within lead count: within each source and seed, the mean AUPRC of all sets with the same number of leads was subtracted, and Spearman's ρ was computed between the centred values of the 26 incomplete sets.", { spacingBefore: 80 });

h2("S3. Patient-level bootstrap with weighted average precision");
P(`For each held-out source, ${int(K.boot_B)} bootstrap resamples drew patients (PTB-XL; ${int(K.ptbxl_patients)} patients) or recordings (other sources) with replacement, and every recording of a drawn patient entered the resample with the patient's multiplicity *w*. For each resample, lead subset and diagnosis, average precision was computed with weights *w*: recordings were sorted by predicted probability, tied probabilities were treated as one threshold, and at each threshold *t* the weighted true-positive and false-positive counts TP(*t*) = Σ *w*_{*j*}*y*_{*j*} and FP(*t*) = Σ *w*_{*j*}(1 − *y*_{*j*}) over recordings with probability ≥ *t* gave precision TP/(TP + FP) and recall TP/Σ *w*_{*j*}*y*_{*j*}. Average precision is Σ_{*t*} (*R*_{*t*} − *R*_{*t*−1}) *P*_{*t*}. This equals scikit-learn's average precision computed on the explicitly resampled data, because duplicating a recording is equivalent to giving it a weight equal to its multiplicity. All 255 subsets and 1,000 resamples were computed with a sparse matrix that maps recordings to tied-score groups.`);
P(`Resampling used predicted probabilities stored at half precision. Recomputed on the original sample, half- and full-precision AUPRC differed by at most ${f(K.boot_f16_max_abs_diff_perseed, 4)} for a single seed (median ${f(K.boot_f16_median_abs_diff_perseed, 4)}) and by at most ${f(K.boot_f16_max_abs_diff, 4)} after averaging over the three seeds, across all subsets, included sources and diagnoses. Point estimates use full precision. Pooled statistics (averages over sources) were bootstrapped by averaging the *b*-th resample of each source, which treats sources as independent samples. Intervals are 2.5th and 97.5th percentiles. Shapley values, interaction indices, R^{2} values and Kendall's *W* were recomputed within every resample, so their intervals include the dependence between subsets that share recordings.`);

h2("S4. Shapley interaction index, regression models and agreement statistics");
P("**Shapley values.** With *v*(*S*) the AUPRC of subset *S* and *v*(∅) the prevalence, the Shapley value *φ*_{*i*} of lead *i* (Eq. 2 of the main text) is the weighted sum of its marginal contributions *v*(*S* ∪ {*i*}) − *v*(*S*) over all 128 subsets *S* of the other seven leads, with weight *s*!(*n* − *s* − 1)!/*n*!, where *n* = 8 and *s* is the number of leads in *S*. Over the eight leads the values sum to *v*(*N*) − *v*(∅) (largest numerical deviation " + sci(Math.max(K.shapley_efficiency_err, 1e-16)) + "). The AUROC analysis used *v*(∅) = 0.5.");
P("**Interaction index.** For leads *i* and *j*, the Shapley interaction index *I*_{*ij*} is the weighted sum of *v*(*S* ∪ {*i*, *j*}) − *v*(*S* ∪ {*i*}) − *v*(*S* ∪ {*j*}) + *v*(*S*) over all 64 subsets *S* of the other six leads, with weight *s*!(*n* − *s* − 2)!/(*n* − 1)! [Grabisch and Roubens, 1999]. A negative value means that the two leads add less together than the sum of what each adds alone, that is, they carry overlapping information.");
P("**Lead count versus lead presence.** For each source and diagnosis, AUPRC across the 255 subsets was regressed by least squares on (i) eight indicators of lead count (one per count, 8 parameters), (ii) an intercept and eight indicators of lead presence (9 parameters), (iii) both, and (iv) (ii) plus the 28 pairwise products of presence indicators. R^{2} is the share of the variance across subsets that each model explains.");
P("**Agreement across sources.** Kendall's coefficient of concordance *W* = 12 Σ_{*i*} (*R*_{*i*} − *m*(*k* + 1)/2)^{2} / [*m*^{2}(*k*^{3} − *k*)] was computed from the ranks *R*_{*i*} summed over the *m* sources of the *k* = 8 per-source Shapley values, with the *p* value from the χ^{2} approximation *m*(*k* − 1)*W* on *k* − 1 degrees of freedom. Leave-one-source-out stability recomputed the pooled Shapley vector with each source omitted in turn and recorded whether the most informative lead changed.");
h2("S5. Retraining with corrected preprocessing");
P(`ERM was retrained from scratch for CPSC 2018, PTB-XL and Georgia held out (seed 42) with the original configuration file, model, optimizer, training schedule and number of epochs (10). The existing normalized cache was reused, and the correction was applied as each recording was loaded: a lead was treated as missing (its token withheld, as for any absent lead) if it was exactly constant or if any normalized value exceeded ±200, and all remaining values were clipped to ±200. If every lead of a recording was invalid, the clipped leads were kept so that the recording still had an input; this occurred for ${(() => { const nm = (fo) => fo === "cpsc2018" ? "CPSC 2018" : fo === "ptbxl" ? "PTB-XL" : "Georgia"; const E = Object.entries(K.clean_test_all_invalid); const pos = E.filter(([, n]) => n > 0), zero = E.filter(([, n]) => n === 0); const jA = (a) => a.length <= 1 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]; return `${pos.length ? jA(pos.map(([fo, n]) => `${n.toLocaleString("en-US")} test recordings in ${nm(fo)}`)) : "no test recordings"}${zero.length && pos.length ? ` and none in ${zero.map(([fo]) => nm(fo)).join(" or ")}` : ""}`; })()}. These recordings were scored with their clipped leads; none was excluded. During training, random lead subsets were drawn first and the invalid leads then removed. DataLoader worker processes were disabled so that the correction applied to every recording. BatchNorm statistics were left as estimated during training. The selected checkpoint (highest validation macro-AUPRC) was evaluated with all 255 subsets of the eight independent leads and with all 12 leads, using the same correction.`);
h2("S6. Gradient-based and occlusion attribution");
P("For each held-out source and diagnosis, up to 500 positive test recordings were sampled without replacement (fixed seed). With all 12 leads present and inputs clipped to ±200, integrated gradients of the diagnosis logit were computed with a zero baseline and 16 midpoint Riemann steps, and gradient × input as the elementwise product of the input and the gradient of the logit at the input. For each recording, the absolute attribution was summed over time within each lead, and lead importance was the mean over recordings; shares were computed over the 12 leads and over the eight independent leads. Agreement with Shapley values was measured by Spearman's ρ between the pooled (source-averaged) share vectors over the eight independent leads, and within each source. For the leave-one-out analysis, each of the 12 leads was in turn removed (its token withheld) or zero-filled (its signal set to zero while its token was kept), and AUPRC was compared with the full 12-lead input.");
h2("S7. Comparison of lead rankings and transfer of lead selection");
P("All quantities were computed from the seed-averaged games used for the Shapley analysis (Supplementary Data 2), with *v*(∅) equal to prevalence. Stand-alone score: *v*({*i*}) − *v*(∅). Leave-one-out score: *v*(*N*) − *v*(*N* ∖ {*i*}), the loss when lead *i* is withheld from the eight-lead set (removal, not zero-filling). Greedy forward selection started from the empty set and added at each step the lead that maximized *v*; its score was the reverse of the step at which a lead entered. Agreement across sources was Kendall's *W* over the included held-out sources (ties given average ranks); agreement across seeds was *W* between the three seeds' rankings within each source, using each seed's own game, summarized by the median over sources.");
P("Transfer of lead selection was evaluated by leaving each source out in turn. For the held-out source *s* and size *k* = 1–4, each ranking was computed on every other included source and averaged (greedy selection was run once on the mean game of those sources), and the *k* top-ranked leads (ties broken by lead order) formed the chosen subset. Regret was the AUPRC of the best *k*-lead subset in *s* minus the AUPRC of the chosen subset in *s*. The fixed two- and three-lead sets of the PhysioNet/CinC Challenge 2021, I and II, and I, II and V2, were scored against the same best subsets. Paired Wilcoxon signed-rank tests (two-sided, zero differences handled by the default method of SciPy) compared regrets across the 28 included source–diagnosis cells. The analysis is exploratory and was not used to choose any other analysis.");
pb();

// ================================================================= TABLES
h1("Supplementary Tables");

// ---- S1
const MI = csv(`${RES}/S_mask_inventory27.csv`);
const LABEL = { full_12: "All 12 leads", limb_6: "Six limb leads", precordial_6: "Six precordial leads", two_lead_I_II: "I + II", three_lead_I_II_V2: "I + II + V2", single_II: "II alone" };
out.push(tableTitle("**Table S1.** The fixed suite of 27 lead sets used for the reproducibility analysis."));
out.push(table(["Lead set", "Leads", "Number of leads", "Independent channels"],
  MI.sort((a, b) => a.lead_count - b.lead_count || String(a.mask_id).localeCompare(String(b.mask_id)))
    .map(r => [LABEL[r.mask_id] || `Random (${r.mask_id.replace("random_", "").replace("_", " #")})`, r.lead_names.split(",").join(", "), r.lead_count, r.ideal_rank]),
  [2300, 4426, 1150, 1150], { size: 17, margin: 55 }));
out.push(tableNote("Independent channels: the rank of the set, that is, the number of the eight independent leads (I, II, V1–V6) that the set determines; III, aVR, aVL and aVF are linear combinations of I and II. Random sets were drawn once and used unchanged for every run."));

// ---- S2
const CK = csv(`${RES}/S_checkpoints72.csv`);
const order = { erm: 0, domain: 1, lead: 2, joint: 3 };
out.push(tableTitle("**Table S2.** (a) Functional audit of all 72 checkpoints."));
out.push(table(["Objective", "Held-out source", "Seed", "Epoch", "Validation macro-AUPRC", "Largest BN running variance", "Probability SD (median)", "Mean test AUROC", "Status"],
  CK.sort((a, b) => order[a.method] - order[b.method] || FOLDS.indexOf(a.fold) - FOLDS.indexOf(b.fold) || a.seed - b.seed)
    .map(r => [OBJ[r.method], SRC[r.fold], r.seed, r.best_epoch, f(r.selected_val, 3), bnv(r.bn_var_max), small(r.test_prob_sd_median), f(r.test5_auroc_full12, 3),
      String(r.broken) === "True" ? "**Non-functional**" : "Functional"]),
  [950, 1300, 600, 600, 1050, 1250, 1100, 1000, 1176], { size: 15, margin: 40 }));
out.push(tableNote(`Epoch, selected epoch (highest validation macro-AUPRC, all 12 leads). Largest BN running variance, maximum over all channels of the ${K.n_bn_layers} BatchNorm layers. Probability SD, median over the 26 classes of the standard deviation of predicted probabilities across test recordings. Mean test AUROC, average over CRBBB, CLBBB, IAVB, NSR and PAC with all 12 leads. Non-functional: selected validation macro-AUPRC below 0.20; no checkpoint fell between ${f(K.gap_lo, 3)} and ${f(K.gap_hi, 3)}.`));
const PIL = csv(`${RES}/S_pilot_runs.csv`);
out.push(tableTitle("**Table S2.** (b) Pilot runs of the same preprocessing pipeline (not part of the 72-run programme)."));
out.push(table(["Run", "Epochs", "Best validation macro-AUPRC", "Largest BN running variance"],
  PIL.map(r => [String(r.run).replace(/_/g, " "), r.epochs, f(r.val_max, 3), bnv(r.bn_var_max)]), [3800, 1200, 2000, 2026], { size: 17, margin: 55 }));
out.push(tableNote("Run names as recorded; all four runs used seed 42 and the preprocessing of the main programme."));
const TRM = csv(`${RES}/S_trainmode_auprc72.csv`);
out.push(tableTitle("**Table S2.** (c) Macro-AUPRC on the training batches in the final epoch (training mode, BatchNorm with mini-batch statistics)."));
out.push(table(["Selected checkpoint", "Runs", "Median", "Range"],
  [["Non-functional", "False"], ["Functional", "True"]].map(([lab]) => {
    const v = TRM.filter(r => (lab === "Non-functional") === (String(r.broken) === "True")).map(r => r.train_last);
    const s = [...v].sort((a, b) => a - b), med = s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
    return [lab, v.length, f(med), `${f(s[0])}–${f(s[s.length - 1])}`];
  }), [3026, 2000, 2000, 2000], { size: 17, margin: 55 }));
out.push(tableNote("Training-mode metrics are computed on training batches with random lead subsets and dropout, so their level is not comparable with validation metrics; the comparison shows only that both groups learned similarly."));

// ---- S3
const SC = csv(`${RES}/S_scan_by_source.csv`), EX = csv(`${RES}/S_extreme_exposure_by_fold.csv`);
out.push(tableTitle("**Table S3.** Extreme normalized values in the signal cache. (a) By source."));
out.push(table(["Source", "Recordings", "Leads > 10^{2}", "Leads > 10^{3}", "Leads > 10^{5}", "Recordings with a lead > 10^{3}", "Largest value", "99th percentile of per-lead maxima"],
  FOLDS.map(fo => { const r = SC.find(x => x.domain_id === fo);
    return [SRC[fo], int(r.records), int(r.leads_gt_1e2), int(r.leads_gt_1e3), int(r.leads_gt_1e5), int(r.records_with_any_lead_gt_1e3), r.max_abs_overall >= 1000 ? sci(r.max_abs_overall) : f(r.max_abs_overall, 0), f(r.p99_max_abs, 1)]; }),
  [1500, 1050, 950, 950, 950, 1250, 1200, 1176], { size: 16, margin: 45 }));
out.push(tableNote(`Values are absolute normalized amplitudes (Eq. 1 of the main text). In addition, ${int(K.scan_flat_leads)} of ${int(K.scan_total_leads)} leads (${f(100 * K.scan_flat_leads / K.scan_total_leads, 2)}%) were exactly constant; these normalize to zero rather than to extreme values.`));
out.push(tableTitle("**Table S3.** (b) Recordings with at least one lead above 10^{3}, by fold."));
out.push(table(["Held-out source", "Training", "Validation", "Test", "Training batches per epoch", "Batches per affected recording"],
  FOLDS.map(fo => { const r = EX.find(x => x.fold === fo); return [SRC[fo], r.train, r.val, r.test, int(r.train_batches_per_epoch), f(r.train_batches_per_epoch / r.train, 1)]; }),
  [1800, 1200, 1200, 1100, 1900, 1826], { size: 17, margin: 55 }));

// ---- S4
const P8 = csv(`${RES}/S_phase8_recal6.csv`);
out.push(tableTitle("**Table S4.** Clipped versus unclipped re-estimation of BatchNorm statistics on six ERM checkpoints (validation data only)."));
out.push(table([["", "", { text: "Saved statistics", span: 2, rule: true }, { text: "Clipped (±200)", span: 2, rule: true }, { text: "Unclipped", span: 2, rule: true }],
  ["Held-out source", "Seed", "Val. macro-AUPRC", "Largest BN variance", "Val. macro-AUPRC", "Largest BN variance", "Val. macro-AUPRC", "Largest BN variance"]],
  P8.map(r => { const [, fo, sd] = String(r.run).split(":");
    return [SRC[fo], sd, f(r.saved_val_macro_auprc, 3), bnv(r.saved_bn_var_max), f(r.clip_val_macro_auprc, 3), bnv(r.clip_bn_var_max), f(r.noclip_val_macro_auprc, 3), bnv(r.noclip_bn_var_max)]; }),
  [1500, 700, 1100, 1150, 1100, 1150, 1100, 1226], { size: 16, margin: 45 }));
out.push(tableNote("Each re-estimation used 400 training mini-batches with random lead subsets. The first four checkpoints were non-functional and the last two functional with their saved statistics."));

// ---- S5
const P9 = csv(`${RES}/S_phase9_recal18.csv`);
out.push(tableTitle("**Table S5.** Re-estimation of BatchNorm statistics (clip ±200, 400 batches) for all 18 ERM checkpoints."));
out.push(table(["Held-out source", "Seed", "Epoch", "Val. macro-AUPRC, saved", "Val. macro-AUPRC, re-estimated", "Largest BN variance, saved", "Largest BN variance, re-estimated", "Status before repair"],
  P9.sort((a, b) => FOLDS.indexOf(a.fold) - FOLDS.indexOf(b.fold) || a.seed - b.seed)
    .map(r => [SRC[r.fold], r.seed, r.source_best_epoch, f(r.original_val_macro_auprc, 3), f(r.recal_val_macro_auprc, 3), bnv(r.saved_bn_var_max), bnv(r.recal_bn_var_max),
      r.original_val_macro_auprc < 0.2 ? "**Non-functional**" : "Functional"]),
  [1500, 650, 650, 1150, 1250, 1250, 1300, 1276], { size: 16, margin: 45 }));
out.push(tableNote("Epoch, originally selected epoch (only the selected checkpoint had been saved)."));

// ---- S6
const O12 = csv(`${RES}/S_full12_performance_original.csv`), R12 = csv(`${RES}/T2_full12_performance.csv`);
out.push(tableTitle("**Table S6.** Full-12 test AUPRC before and after repair (ERM; mean (SD) across three seeds)."));
out.push(table(["Held-out source", ...DX],
  FOLDS.map(fo => [SRC[fo], ...DX.map(d => { const o = O12.find(x => x.fold === fo && x.dx === d), r = R12.find(x => x.fold === fo && x.dx === d);
    return `${f(o.auprc_mean, 3)} (${f(o.auprc_sd, 3)}) → ${f(r.auprc_mean, 3)} (${f(r.auprc_sd, 3)})${EXCL.has(`${d}|${fo}`) ? "^{†}" : ""}`; })]),
  [1426, 1520, 1520, 1520, 1520, 1520], { size: 15, margin: 40 }));
out.push(tableNote(`Original → repaired. Across source–diagnosis cells, the seed SD fell from a median of ${f(K.seedsd_orig_median, 3)} (maximum ${f(K.seedsd_orig_max, 3)}) to ${f(K.seedsd_recal_median, 3)} (maximum ${f(K.seedsd_recal_max, 3)}). ^{†} Fewer than 50 positives; not used in lead analyses.`));

// ---- S7 (moved from the main text)
{
  const M = JSON.parse(fs.readFileSync("/home/claude/v81/results/moved_tables.json", "utf8")).clean;
  out.push(tableTitle(`**Table S7.** ${M.title}`));
  out.push(table(M.header, M.rows, M.widths, M.opts));
  out.push(tableNote(M.note));
}
// ---- S8
const CRt = csv(`${RES}/S_clean_vs_repaired.csv`);
out.push(tableTitle("**Table S8.** Retraining with corrected preprocessing (clean) versus repaired checkpoints, by fold and diagnosis (ERM, seed 42)."));
out.push(table(["Held-out source", "Diagnosis", "Positives", "Spearman ρ", "Top lead, clean", "Top lead, repaired", "R^{2} gain, clean", "R^{2} gain, repaired", "Eight-lead AUPRC, clean", "Eight-lead AUPRC, repaired"],
  CRt.sort((a, b) => FOLDS.indexOf(a.fold) - FOLDS.indexOf(b.fold) || DX.indexOf(a.dx) - DX.indexOf(b.dx))
    .map(r => [SRC[r.fold], r.dx, int(r.positives), f(r.spearman), r.top_clean, r.top_repaired, f(r.r2_gain_clean), f(r.r2_gain_repaired), f(r.auprc8_clean, 3), f(r.auprc8_repaired, 3)]),
  [1150, 800, 800, 800, 850, 900, 900, 950, 950, 926], { size: 15, margin: 35 }));
out.push(tableNote("Spearman ρ between the clean and repaired Shapley vectors over the eight independent leads. R^{2} gain: variance in AUPRC across the 255 subsets explained by lead presence minus that explained by lead count."));

// ---- S9 (moved from the main text)
{
  const M = JSON.parse(fs.readFileSync("/home/claude/v81/results/moved_tables.json", "utf8")).repro;
  out.push(tableTitle(`**Table S9.** ${M.title}`));
  out.push(table(M.header, M.rows, M.widths, M.opts));
  out.push(tableNote(M.note));
}
// ---- S10
const T3 = csv(`${RES}/T3_reproducibility_decomposition.csv`);
const COMP = [["source", "Source"], ["count", "Lead count"], ["identity_within_count", "Identity within count"], ["source_x_count", "Source × count"],
  ["source_x_identity", "Source × identity"], ["seed_offset", "Seed offset"], ["seed_x_mask", "Seed × lead set"]];
out.push(tableTitle("**Table S10.** Variance partition of AUPRC retention on the fixed suite (% of total), and ranking agreement, original → repaired (ERM)."));
const t3 = (v, d, c) => T3.find(r => r.version === v && r.dx === d)[c];
out.push(table(["", ...DX], [
  ...COMP.map(([c, lab]) => [lab, ...DX.map(d => `${f(t3("original", d, c), 1)} → ${f(t3("recalibrated", d, c), 1)}`)]),
  [{ text: "Ranking agreement (median Spearman ρ)", span: 6, italics: true, bold: false, align: AlignmentType.LEFT }],
  ["Sources, seed-averaged AUPRC", ...DX.map(d => `${f(t3("original", d, "raw_src"))} → ${f(t3("recalibrated", d, "raw_src"))}`)],
  ["Sources, seed-averaged, count-centred", ...DX.map(d => `${f(t3("original", d, "adj_src"))} → ${f(t3("recalibrated", d, "adj_src"))}`)],
  ["Seeds within source, count-centred", ...DX.map(d => `${f(t3("original", d, "within_seed"))} → ${f(t3("recalibrated", d, "within_seed"))}`)],
  ["   Interquartile range", ...DX.map(d => `${f(t3("recalibrated", d, "within_q1"))} to ${f(t3("recalibrated", d, "within_q3"))}`)],
  ["Sources at same seed, count-centred", ...DX.map(d => `${f(t3("original", d, "cross_seed"))} → ${f(t3("recalibrated", d, "cross_seed"))}`)],
  ["   Interquartile range", ...DX.map(d => `${f(t3("recalibrated", d, "cross_q1"))} to ${f(t3("recalibrated", d, "cross_q3"))}`)],
], [2626, 1280, 1280, 1280, 1280, 1280], { size: 16, margin: 45 }));
out.push(tableNote("Components are defined in Supplementary Methods S2. Interquartile ranges are for the repaired checkpoints. CLBBB and NSR exclude CPSC Extra."));

// ---- S11
const R2 = csv(`${RES}/S_r2_by_source.csv`);
out.push(tableTitle("**Table S11.** Variance in AUPRC across the 255 subsets explained by lead count and by lead presence (R^{2}), by source and diagnosis."));
out.push(table(["Diagnosis", "Held-out source", "Lead count (8)", "Lead presence (9)", "Count + presence", "Presence + pairs (37)", "Presence − count"],
  DX.flatMap(d => R2.filter(r => r.dx === d).sort((a, b) => FOLDS.indexOf(a.fold) - FOLDS.indexOf(b.fold))
    .map((r, i) => [i === 0 ? d : "", SRC[r.fold], f(r.r2_count), f(r.r2_leads), f(r.r2_count_plus_leads), f(r.r2_pairwise), f(r.r2_leads - r.r2_count)])),
  [1100, 1650, 1250, 1300, 1250, 1300, 1176], { size: 16, margin: 45 }));
out.push(tableNote("Numbers of parameters in parentheses. R^{2} computed on AUPRC averaged over three training seeds. Bootstrap intervals for the difference are summarized in Table 3 of the main text (median across sources)."));

// ---- S12
const SB = csv(`${RES}/S_shapley_by_source.csv`);
out.push(tableTitle("**Table S12.** Shapley values (AUPRC units) by held-out source, averaged over three training seeds; the most informative lead in each source is in bold."));
const s9rows = [];
DX.forEach(d => {
  s9rows.push([{ text: d, span: 9, bold: true, align: AlignmentType.LEFT }]);
  FOLDS.filter(fo => !EXCL.has(`${d}|${fo}`)).forEach(fo => {
    const vals = B8.map(l => SB.find(r => r.dx === d && r.fold === fo && r.lead === l).shapley);
    const top = vals.indexOf(Math.max(...vals));
    s9rows.push([SRC[fo], ...vals.map((v, i) => (i === top ? `**${f(v, 3)}**` : f(v, 3)))]);
  });
});
out.push(table(["Held-out source", ...B8], s9rows, [1746, 910, 910, 910, 910, 910, 910, 910, 910], { size: 16, margin: 45 }));
out.push(tableNote("95% patient-level bootstrap intervals for every value are given in Supplementary Data 1."));

// ---- S13
const SS = csv(`${RES}/S_seed_stability_by_source.csv`);
out.push(tableTitle("**Table S13.** Stability of Shapley attribution across the three training seeds, by held-out source."));
out.push(table(["Diagnosis", "Held-out source", "Kendall's *W* between seeds", "Leading lead, seed 42", "Seed 123", "Seed 2026"],
  DX.flatMap(d => SS.filter(r => r.dx === d).sort((a, b) => FOLDS.indexOf(a.fold) - FOLDS.indexOf(b.fold))
    .map((r, i) => [i === 0 ? d : "", SRC[r.fold], f(r.W_across_seeds), r.top_seed42, r.top_seed123, r.top_seed2026])),
  [1200, 1800, 1700, 1500, 1400, 1426], { size: 16, margin: 45 }));
out.push(tableNote("*W* = 1 means identical lead rankings in all three seeds. Seeds 123 and 2026 were evaluated after the stability criteria had been fixed (main text, Section 2.8)."));

// ---- S14
const IN = csv(`${RES}/S_shapley_interactions.csv`);
out.push(tableTitle("**Table S14.** Pairwise Shapley interaction indices (AUPRC units, averaged over three training seeds and held-out sources)."));
const pairs = [...new Set(IN.map(r => r.pair))];
out.push(table(["Lead pair", ...DX], pairs.map(pr => [pr.replace("-", "–"), ...DX.map(d => { const r = IN.find(x => x.dx === d && x.pair === pr);
  return `${f(r.interaction, 3)}${r.ci_hi >= 0 ? "^{†}" : ""}`; })]), [1526, 1500, 1500, 1500, 1500, 1500], { size: 16, margin: 45 }));
out.push(tableNote(DX.every(d => K[`int_${d}_n_neg_sig`] === 28) ? "Negative values indicate overlapping information. The 95% bootstrap intervals of all 140 indices lie below zero." : "Negative values indicate overlapping information. ^{†} 95% bootstrap interval includes or exceeds zero; all other intervals lie below zero."));

// ---- S15
const GRt = csv(`${RES}/S_gradient_vs_shapley.csv`);
out.push(tableTitle("**Table S15.** Gradient-based lead attribution (shares over the eight independent leads, %) compared with Shapley values (ERM, seed 42)."));
out.push(table(["Method", "Diagnosis", ...B8, "Top lead (Shapley)", "ρ pooled", "ρ by source (median)"],
  GRt.map(r => [r.method === "integrated_gradients" ? "Integrated gradients" : "Gradient × input", r.dx,
    ...B8.map(l => pct(r[`share_${l}`])), `${r.top_gradient} (${r.top_shapley})`, f(r.rho_pooled), f(r.rho_source_median)]),
  [1300, 750, 560, 560, 560, 560, 560, 560, 560, 560, 1000, 700, 816], { size: 14, margin: 30 }));
out.push(tableNote(`Shares are averages over held-out sources. ρ, Spearman correlation with the seed-42 Shapley values of the same models. On average ${pct(K.grad_derived_share_lo, 0)}–${pct(K.grad_derived_share_hi, 0)}% of the 12-lead gradient attribution fell on the derived leads III, aVR, aVL and aVF (not shown).`));

// ---- S16
const LQ = csv(`${RES}/S_leave_one_out_mask_vs_zero.csv`);
const L12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
out.push(tableTitle("**Table S16.** AUPRC lost when one lead is left out of the full 12-lead input: removed / zero-filled (ERM, seed 42; mean over held-out sources)."));
out.push(table(["Lead", ...DX], [
  ...L12.map(l => [l, ...DX.map(d => { const r = LQ.find(x => x.dx === d && x.lead === l); return `${f(r.mask, 4)} / ${f(r.zero, 4)}`; })]),
  ["Spearman ρ, removed vs zero-filled", ...DX.map(d => f(K[`loo_${d}_rho`]))],
], [1726, 1460, 1460, 1460, 1460, 1460], { size: 15, margin: 40 }));
out.push(tableNote("Removed: the lead's token is withheld, as the model was trained to handle. Zero-filled: the lead is kept but its signal is set to zero. Negative values mean AUPRC rose slightly when the lead was left out."));

// ---- S17
const AU = csv(`${RES}/S_auroc_shapley.csv`), PO = csv(`${RES}/T4_shapley_pooled.csv`);
out.push(tableTitle("**Table S17.** Shapley shares (%) of the gain over the uninformative value, AUPRC versus AUROC."));
out.push(table(["Lead", ...DX.map(d => `${d}`)], [
  ...B8.map(l => [l, ...DX.map(d => `${pct(PO.find(r => r.dx === d && r.lead === l).share)} / ${pct(AU.find(r => r.dx === d && r.lead === l).share)}`)]),
  ["Spearman ρ between orderings", ...DX.map(d => f(K[`auroc_${d}_rho`]))],
  ["Top three leads, AUPRC", ...DX.map(d => K[`auprc_${d}_top3`].join(", "))],
  ["Top three leads, AUROC", ...DX.map(d => K[`auroc_${d}_top3`].join(", "))],
], [2026, 1400, 1400, 1400, 1400, 1400], { size: 16, margin: 45 }));
out.push(tableNote(`Each cell gives AUPRC share / AUROC share. Uninformative values: prevalence for AUPRC and 0.5 for AUROC. For CLBBB, full-12 AUROC was ${f(K.full12_auroc_lo_CLBBB, 2)}–${f(K.full12_auroc_hi_CLBBB, 2)}, so AUROC-based shares are compressed towards 12.5%.`));

// ---- S18 ranking agreement
{
  const RC = csv(`${RES}/S_ranking_comparison.csv`);
  const RM = ["Stand-alone", "Leave-one-out", "Greedy forward", "Shapley"];
  out.push(tableTitle("**Table S18.** Agreement of lead rankings across held-out sources (Kendall's *W*) and across training seeds (median *W* over sources), by diagnosis."));
  out.push(table(["Diagnosis", ...RM.map(m => `${m}: sources / seeds`)],
    DX.map(d => [d, ...RM.map(m => { const r = RC.find(x => x.dx === d && x.method === m); return `${f(r.W_across_sources)} / ${f(r.median_W_across_seeds)}`; })]),
    [1426, 1900, 1900, 1900, 1900], { size: 16, margin: 45 }));
  out.push(tableNote("Rankings computed from the same games: stand-alone performance, leave-one-out loss from the eight-lead set, order of entry in greedy forward selection, and Shapley value (Supplementary Methods S7). CLBBB and NSR exclude CPSC Extra."));
}
// ---- S19 best subsets
{
  const BS = csv(`${RES}/S_best_subsets.csv`);
  out.push(tableTitle("**Table S19.** Best lead subset of each size on pooled data (mean AUPRC over included held-out sources, three-seed average)."));
  out.push(table(["Diagnosis", "Size", "Best subset", "AUPRC", "Median subset of this size", "Worst subset of this size", "Eight leads"],
    BS.filter(r => r.k <= 4).map(r => [r.k === 1 ? r.dx : "", String(r.k), r.best_subset.split(",").join(", "), f(r.pooled_auprc, 3), f(r.median_subset_auprc, 3), f(r.worst_auprc, 3), r.k === 1 ? f(r.full8_auprc, 3) : ""]),
    [1226, 700, 1900, 1100, 1400, 1400, 1300], { size: 16, margin: 40 }));
  out.push(tableNote("Pooled values average the same subset across sources and can differ from the best subset in any single source; per-source values for all 255 subsets are in Supplementary Data 2."));
}
// ---- S20 transfer regret
{
  const TR = csv(`${RES}/S_selection_transfer.csv`);
  const MM = ["Stand-alone", "Leave-one-out", "Greedy forward", "Shapley", "Challenge 2021 set"];
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const rows = [];
  DX.forEach(d => [1, 2, 3, 4].forEach(k => rows.push([k === 1 ? d : "", String(k), ...MM.map(m => { const v = TR.filter(r => r.dx === d && r.k === k && r.method === m).map(r => r.regret); return v.length ? f(mean(v), 3) : "—"; })])));
  out.push(tableTitle("**Table S20.** Mean regret (AUPRC) of lead subsets chosen from the other sources' rankings, by diagnosis and subset size."));
  out.push(table(["Diagnosis", "Size", "Stand-alone", "Leave-one-out", "Greedy forward", "Shapley", "Fixed Challenge set"], rows,
    [1226, 700, 1420, 1420, 1420, 1420, 1420], { size: 16, margin: 40 }));
  out.push(tableNote("Regret: AUPRC of the best subset of that size in the held-out source minus AUPRC of the chosen subset; mean over held-out sources (six, or five for CLBBB and NSR). Fixed Challenge sets: I, II (two leads) and I, II, V2 (three leads)."));
}

pb();

// ================================================================= FIGURES
h1("Supplementary Figures");
out.push(...figure(`${FIG}/FigS1_validation_histories72.png`, 600, "**Fig. S1.** Validation macro-AUPRC by epoch for all 72 training runs (six held-out sources × three seeds × four objectives). Dots mark the selected epoch; colour shows whether the selected checkpoint was functional (validation macro-AUPRC ≥ 0.20)."));
out.push(...figure(`${FIG}/FigS2_shapley_by_source.png`, 600, "**Fig. S2.** Shapley share of the AUPRC gain over prevalence for each lead, diagnosis and held-out source (repaired ERM checkpoints, AUPRC averaged over three training seeds). Boxes mark the most informative lead in each source. CPSC Extra is excluded for CLBBB and NSR (fewer than 50 positives)."));

h1("Supplementary Data");
P("**Supplementary Data 1** (SupplementaryData1_shapley_by_source.csv). One row per diagnosis, held-out source and lead (224 rows): Shapley value in AUPRC units averaged over three training seeds (*shapley*), 95% patient-level bootstrap interval (*ci_lo*, *ci_hi*) and share of the AUPRC gain over prevalence (*share*).");
P("**Supplementary Data 2** (SupplementaryData2_exhaustive255.csv). One row per training seed, held-out source, diagnosis and lead subset (22,950 rows = 3 seeds × 6 sources × 5 diagnoses × 255 subsets): seed, leads in the subset, number of leads, positive recordings, recordings, prevalence, AUPRC and AUROC (repaired ERM checkpoints). The two excluded cells (CPSC Extra for CLBBB and NSR) are included for completeness.");

h2("Supplementary references");
["S. Sagawa, P.W. Koh, T.B. Hashimoto, P. Liang, Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization, in: International Conference on Learning Representations, 2020.",
 "M. Grabisch, M. Roubens, An axiomatic approach to the concept of interaction among players in cooperative games, Int. J. Game Theory 28 (1999) 547–565. https://doi.org/10.1007/s001820050125"]
  .forEach(t => out.push(para(t, { size: 22, line: 276 })));

const doc = new Document({
  creator: "Authors", title: "Supplementary material",
  styles: { default: { document: { run: { font: H.FONT, size: H.BODY } } } },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, suppressLineNumbers: true, children: [new TextRun({ text: "S", font: H.FONT, size: 20 }), new TextRun({ children: [PageNumber.CURRENT], font: H.FONT, size: 20 })] })] }) },
    children: out,
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync("/home/claude/v81/out/ECG_V8.1_Supplementary.docx", buf); console.log("supplement written"); });
