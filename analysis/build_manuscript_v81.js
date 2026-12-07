// Builds ECG_V8_Manuscript.docx. Every number comes from /home/claude/v8/results.
const fs = require("fs");
const H = require("./docx_helpers.js");
const { docx, para, heading, table, tableTitle, tableNote, figure, f, ci, ciB, sci, pct, int, wordCount } = H;
const { Document, Packer, Paragraph, TextRun, AlignmentType, Footer, PageNumber, LineNumberRestartFormat, PageBreak, LevelFormat } = docx;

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
const T1 = csv(`${RES}/T1_splits_support.csv`), T2 = csv(`${RES}/T2_full12_performance.csv`);
const T3 = csv(`${RES}/T3_reproducibility_decomposition.csv`), PO = csv(`${RES}/T4_shapley_pooled.csv`);
const P8 = csv(`${RES}/S_phase8_recal6.csv`), AUR = csv(`${RES}/S_auroc_shapley.csv`);
const DX = ["CRBBB", "CLBBB", "IAVB", "NSR", "PAC"];
const SRC = { chapman_shaoxing: "Chapman–Shaoxing", cpsc2018: "CPSC 2018", cpsc_extra: "CPSC Extra", georgia: "Georgia", ningbo: "Ningbo", ptbxl: "PTB-XL" };
const FOLDS = Object.keys(SRC);
const EXCL = new Set(["NSR|cpsc_extra", "CLBBB|cpsc_extra"]);
const r27 = (v, dx, c) => T3.find(r => r.version === v && r.dx === dx)[c];
const seedRel = (v, dx) => r27(v, dx, "seed_offset") + r27(v, dx, "seed_x_mask");
const range = (vals, d = 2) => `${f(Math.min(...vals), d)}–${f(Math.max(...vals), d)}`;
const share = (dx, lead) => PO.find(r => r.dx === dx && r.lead === lead).share;
const shap = (dx, lead) => PO.find(r => r.dx === dx && r.lead === lead).shapley;

// ---------------------------------------------------------------- references (Elsevier numbered style)
const REF = {
  reyna2021: "M.A. Reyna, N. Sadr, E.A. Perez Alday, A. Gu, A.J. Shah, C. Robichaux, et al., Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021, in: 2021 Computing in Cardiology (CinC), vol. 48, 2021, pp. 1–4. https://doi.org/10.23919/CinC53138.2021.9662687",
  reyna2022a: "M.A. Reyna, N. Sadr, E.A. Perez Alday, A. Gu, A.J. Shah, C. Robichaux, et al., Issues in the automated classification of multilead ECGs using heterogeneous labels and populations, Physiol. Meas. 43 (2022) 084001. https://doi.org/10.1088/1361-6579/ac79fd",
  nguyen2025: "H.D. Nguyen, T.-T. Pham, N. Le, V. Nguyen, TolerantECG: a foundation model for imperfect electrocardiogram, in: Proceedings of the 33rd ACM International Conference on Multimedia, 2025, pp. 8097–8105. https://doi.org/10.1145/3746027.3755287",
  srivastava2025: "A. Srivastava, D. Sheet, A. Patra, L2G-ECG: learning to generate missing leads in ECG signals using adversarial autoencoder, IEEE J. Biomed. Health Inform. (2025). https://doi.org/10.1109/JBHI.2025.3587428",
  lunelli2026: "R. Lunelli, A. Nicolson, S.M. Pröll, S.J. Reinstadler, A. Bauer, C. Dlaska, BenchECG and xECG: a benchmark and baseline for ECG foundation models, npj Digit. Med. (2026). https://doi.org/10.1038/s41746-026-03196-y",
  tomasic2014: "I. Tomašić, R. Trobec, Electrocardiographic systems with reduced numbers of leads—synthesis of the 12-lead ECG, IEEE Rev. Biomed. Eng. 7 (2014) 126–142. https://doi.org/10.1109/RBME.2013.2264282",
  vandeleur2020: "R.R. van de Leur, L.J. Blom, E. Gavves, I.E. Hof, J.F. van der Heijden, N.C. Clappers, P.A. Doevendans, R.J. Hassink, R. van Es, Automatic triage of 12-lead ECGs using deep convolutional neural networks, J. Am. Heart Assoc. 9 (2020) e015138. https://doi.org/10.1161/JAHA.119.015138",
  surawicz2009: "B. Surawicz, R. Childers, B.J. Deal, L.S. Gettes, et al., AHA/ACCF/HRS recommendations for the standardization and interpretation of the electrocardiogram: part III: intraventricular conduction disturbances, Circulation 119 (2009) e235–e240. https://doi.org/10.1161/CIRCULATIONAHA.108.191095",
  goldbergerbook: "A.L. Goldberger, Z.D. Goldberger, A. Shvilkin, Goldberger's Clinical Electrocardiography: A Simplified Approach, 9th ed., Elsevier, Philadelphia, PA, 2018.",
  zhangd2021: "D. Zhang, S. Yang, X. Yuan, P. Zhang, Interpretable deep learning for automatic diagnosis of 12-lead electrocardiogram, iScience 24 (2021) 102373. https://doi.org/10.1016/j.isci.2021.102373",
  lai2021: "C. Lai, S. Zhou, N.A. Trayanova, Optimal ECG-lead selection increases generalizability of deep learning on ECG abnormality classification, Philos. Trans. R. Soc. A 379 (2021) 20200258. https://doi.org/10.1098/rsta.2020.0258",
  ramirez2024: "E. Ramirez, S. Ruiperez-Campillo, R. Casado-Arroyo, J.L. Merino, J.E. Vogt, F. Castells, J. Millet, The art of selecting the ECG input in neural networks to classify heart diseases: a dual focus on maximizing information and reducing redundancy, Front. Physiol. 15 (2024) 1452829. https://doi.org/10.3389/fphys.2024.1452829",
  zhangx2026: "X. Zhang, H. Cai, H. Duan, X. Lu, Systematic benchmark of reduced-lead configurations for 12-lead ECG reconstruction: multi-model evaluation across all possible subsets, Front. Cardiovasc. Med. 13 (2026) 1856211. https://doi.org/10.3389/fcvm.2026.1856211",
  bender2023: "T. Bender, J.M. Beinecke, D. Krefting, C. Müller, H. Dathe, T. Seidler, N. Spicher, A.-C. Hauschild, Analysis of a deep learning model for 12-lead ECG classification reveals learned features similar to diagnostic criteria, IEEE J. Biomed. Health Inform. (2023). https://doi.org/10.1109/JBHI.2023.3271858",
  covert2021: "I. Covert, S. Lundberg, S.-I. Lee, Explaining by removing: a unified framework for model explanation, J. Mach. Learn. Res. 22 (209) (2021) 1–90.",
  leinonen2024: "T. Leinonen, D. Wong, A. Vasankari, A. Wahab, R. Nadarajah, M. Kaisti, A. Airola, Empirical investigation of multi-source cross-validation in clinical ECG classification, Comput. Biol. Med. 183 (2024) 109271. https://doi.org/10.1016/j.compbiomed.2024.109271",
  shapley1953: "L.S. Shapley, A value for n-person games, in: H.W. Kuhn, A.W. Tucker (Eds.), Contributions to the Theory of Games II, Annals of Mathematics Studies 28, Princeton University Press, Princeton, NJ, 1953, pp. 307–317.",
  lundberg2017: "S.M. Lundberg, S.-I. Lee, A unified approach to interpreting model predictions, in: Advances in Neural Information Processing Systems 30, 2017, pp. 4765–4774.",
  bouthillier2021: "X. Bouthillier, P. Delaunay, M. Bronzi, A. Trofimov, B. Nichyporuk, J. Szeto, et al., Accounting for variance in machine learning benchmarks, Proc. Mach. Learn. Syst. 3 (2021) 747–769.",
  kapoor2023: "S. Kapoor, A. Narayanan, Leakage and the reproducibility crisis in machine-learning-based science, Patterns 4 (2023) 100804. https://doi.org/10.1016/j.patter.2023.100804",
  ioffe2015: "S. Ioffe, C. Szegedy, Batch normalization: accelerating deep network training by reducing internal covariate shift, in: Proceedings of the 32nd International Conference on Machine Learning, PMLR 37, 2015, pp. 448–456.",
  reyna2022b: "M. Reyna, N. Sadr, A. Gu, E.A. Perez Alday, C. Liu, S. Seyedi, A. Shah, G.D. Clifford, Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021 (version 1.0.3), PhysioNet (2022). https://doi.org/10.13026/34va-7q14",
  goldberger2000: "A.L. Goldberger, L.A.N. Amaral, L. Glass, J.M. Hausdorff, P.C. Ivanov, R.G. Mark, J.E. Mietus, G.B. Moody, C.-K. Peng, H.E. Stanley, PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals, Circulation 101 (2000) e215–e220. https://doi.org/10.1161/01.CIR.101.23.e215",
  zheng2020sd: "J. Zheng, J. Zhang, S. Danioko, H. Yao, H. Guo, C. Rakovski, A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients, Sci. Data 7 (2020) 48. https://doi.org/10.1038/s41597-020-0386-x",
  zheng2020sr: "J. Zheng, H. Chu, D. Struppa, J. Zhang, S.M. Yacoub, H. El-Askary, et al., Optimal multi-stage arrhythmia classification approach, Sci. Rep. 10 (2020) 2898. https://doi.org/10.1038/s41598-020-59821-7",
  zheng2022: "J. Zheng, H. Guo, H. Chu, A large scale 12-lead electrocardiogram database for arrhythmia study (version 1.0.0), PhysioNet (2022). https://doi.org/10.13026/wgex-er52",
  liu2018: "F. Liu, C. Liu, L. Zhao, X. Zhang, X. Wu, X. Xu, et al., An open access database for evaluating the algorithms of electrocardiogram rhythm and morphology abnormality detection, J. Med. Imaging Health Inform. 8 (2018) 1368–1373. https://doi.org/10.1166/jmihi.2018.2442",
  perezalday2020: "E.A. Perez Alday, A. Gu, A.J. Shah, C. Robichaux, A.-K.I. Wong, C. Liu, F. Liu, A.B. Rad, A. Elola, S. Seyedi, Q. Li, A. Sharma, G.D. Clifford, M.A. Reyna, Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020, Physiol. Meas. 41 (2020) 124003. https://doi.org/10.1088/1361-6579/abc960",
  wagner2020: "P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F.I. Lunze, W. Samek, T. Schaeffter, PTB-XL, a large publicly available electrocardiography dataset, Sci. Data 7 (2020) 154. https://doi.org/10.1038/s41597-020-0495-6",
  rousseeuw1993: "P.J. Rousseeuw, C. Croux, Alternatives to the median absolute deviation, J. Am. Stat. Assoc. 88 (1993) 1273–1283. https://doi.org/10.2307/2291267",
  vaswani2017: "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A.N. Gomez, Ł. Kaiser, I. Polosukhin, Attention is all you need, in: Advances in Neural Information Processing Systems 30, 2017, pp. 5998–6008.",
  loshchilov2019: "I. Loshchilov, F. Hutter, Decoupled weight decay regularization, in: International Conference on Learning Representations, 2019. https://openreview.net/forum?id=Bkg6RiCqY7",
  sagawa2020: "S. Sagawa, P.W. Koh, T.B. Hashimoto, P. Liang, Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization, in: International Conference on Learning Representations, 2020. https://openreview.net/forum?id=ryxGuJrFvS",
  wu2021: "Y. Wu, J. Johnson, Rethinking “batch” in BatchNorm, arXiv:2105.07576 (2021). https://doi.org/10.48550/arXiv.2105.07576",
  li2018: "Y. Li, N. Wang, J. Shi, X. Hou, J. Liu, Adaptive batch normalization for practical domain adaptation, Pattern Recognit. 80 (2018) 109–117. https://doi.org/10.1016/j.patcog.2018.03.005",
  pedregosa2011: "F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, et al., Scikit-learn: machine learning in Python, J. Mach. Learn. Res. 12 (2011) 2825–2830.",
  saito2015: "T. Saito, M. Rehmsmeier, The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets, PLOS ONE 10 (2015) e0118432. https://doi.org/10.1371/journal.pone.0118432",
  grabisch1999: "M. Grabisch, M. Roubens, An axiomatic approach to the concept of interaction among players in cooperative games, Int. J. Game Theory 28 (1999) 547–565. https://doi.org/10.1007/s001820050125",
  kendall1939: "M.G. Kendall, B. Babington Smith, The problem of m rankings, Ann. Math. Stat. 10 (1939) 275–287. https://doi.org/10.1214/aoms/1177732186",
  efron1993: "B. Efron, R.J. Tibshirani, An Introduction to the Bootstrap, Chapman & Hall, New York, 1993.",
  paszke2019: "A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, et al., PyTorch: an imperative style, high-performance deep learning library, in: Advances in Neural Information Processing Systems 32, 2019, pp. 8024–8035.",
  wagner2024: "P. Wagner, T. Mehari, W. Haverkamp, N. Strodthoff, Explaining deep learning for ECG analysis: building blocks for auditing and knowledge discovery, Comput. Biol. Med. 176 (2024) 108525. https://doi.org/10.1016/j.compbiomed.2024.108525",
  sundararajan2017: "M. Sundararajan, A. Taly, Q. Yan, Axiomatic attribution for deep networks, in: Proceedings of the 34th International Conference on Machine Learning, PMLR 70, 2017, pp. 3319–3328.",
  ancona2018: "M. Ancona, E. Ceolini, C. Öztireli, M. Gross, Towards better understanding of gradient-based attribution methods for deep neural networks, in: International Conference on Learning Representations, 2018. https://doi.org/10.48550/arXiv.1711.06104",
  sechidis2011: "K. Sechidis, G. Tsoumakas, I. Vlahavas, On the stratification of multi-label data, in: Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2011), Lecture Notes in Computer Science 6913, Springer, Berlin, 2011, pp. 145–158. https://doi.org/10.1007/978-3-642-23808-6_10",
  collins2024: "G.S. Collins, K.G.M. Moons, P. Dhiman, R.D. Riley, A.L. Beam, B. Van Calster, et al., TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods, BMJ 385 (2024) e078378. https://doi.org/10.1136/bmj-2023-078378",
};
const C = H.makeCiter(REF);
const P = (t, o = {}) => para(C.process(t), o);
const MAIN_TEXTS = [];          // for the word count of the main text
const M = (t, o = {}) => { MAIN_TEXTS.push(t); return P(t, o); };

// ---------------------------------------------------------------- derived numbers
const brk = P8.filter(r => r.saved_val_macro_auprc < 0.2).map(r => r.clip_val_macro_auprc);
const audC = AUR.filter(r => r.dx === "CLBBB").map(r => r.share);
const within = (v) => DX.map(d => r27(v, d, "within_seed")), cross = (v) => DX.map(d => r27(v, d, "cross_seed"));
const sxm = (v) => DX.map(d => r27(v, d, "seed_x_mask")), srel = (v) => DX.map(d => seedRel(v, d));
const nPos = DX.reduce((a, d) => a + K[`r2_${d}_src_pos`], 0), nSig = DX.reduce((a, d) => a + K[`r2_${d}_src_sig`], 0);
const nCells = DX.reduce((a, d) => a + K[`ex_${d}_n_src`], 0);
const minLoR2 = Math.min(...DX.map(d => K[`r2_${d}_diff_ci`][0]));
const pW = (d) => (K[`ex_${d}_W_p`] < 0.001 ? "*p* < 0.001" : `*p* = ${f(K[`ex_${d}_W_p`], K[`ex_${d}_W_p`] < 0.01 ? 3 : 2)}`);
const intr = (d) => K[`int_${d}_most_neg`];
const scanSrc = K.scan_recs_by_source;

// ---------------------------------------------------------------- native Word equations
const { Math: OMath, MathRun, MathFraction, MathSum, MathSubScript, MathFunction, MathRoundBrackets, MathSquareBrackets, TabStopType } = docx;
const mr = (t) => new MathRun(t);
const fn = (name, arg) => new MathFunction({ name: [mr(name)], children: [new MathRoundBrackets({ children: [mr(arg)] })] });
function eqPara(math, label) {
  return new Paragraph({
    spacing: { before: 200, after: 200 },   // no explicit line rule: an exact/auto line value clips OMML in some renderers
    keepNext: true,
    tabStops: [{ type: TabStopType.CENTER, position: 4513 }, { type: TabStopType.RIGHT, position: 9026 }],
    children: [new TextRun({ text: "\t", font: H.FONT, size: H.BODY }), math, new TextRun({ text: `\t(${label})`, font: H.FONT, size: H.BODY })],
  });
}
const EQ1 = eqPara(new OMath({ children: [
  mr("z = "),
  new MathFraction({
    numerator: [mr("x − "), fn("median", "x")],
    denominator: [mr("1.4826 · "), fn("MAD", "x"), mr(" + ε")],
  }),
] }), 1);
const EQ2 = eqPara(new OMath({ children: [
  new MathSubScript({ children: [mr("φ")], subScript: [mr("i")] }),
  mr(" = "),
  new MathSum({
    subScript: [mr("S ⊆ N∖{i}")],
    children: [
      new MathFraction({ numerator: [mr("s! (n − s − 1)!")], denominator: [mr("n!")] }),
      new MathSquareBrackets({ children: [mr("v(S ∪ {i}) − v(S)")] }),
    ],
  }),
] }), 2);

// ================================================================= TITLE PAGE
const TITLE = "Which leads, not how many: exhaustive Shapley attribution of reduced-lead ECG classification across six held-out sources";
const children = [];
children.push(new Paragraph({ spacing: { after: 240, line: 360 }, children: [new TextRun({ text: TITLE, font: H.FONT, size: 32, bold: true })] }));
children.push(para("**Running title:** Which ECG leads matter across sources"));
children.push(para("[Author names]^{a}, [Author names]^{b} — *to be completed by the authors*"));
children.push(para("^{a} [Department, institution, city, country]"));
children.push(para("^{b} [Department, institution, city, country]"));
children.push(para("**Corresponding author:** [Name, postal address, e-mail; ORCID iDs for all authors]"));

// ================================================================= HIGHLIGHTS
const HIGHLIGHTS = [
  "Which leads are kept explains more AUPRC variance than lead count for 5 diagnoses",
  "V1 matters most for bundle-branch blocks and lead II for first-degree AV block",
  "Exact Shapley values from all 255 lead subsets in 6 held-out sources and 3 seeds",
  "Gradient and zero-fill attributions diverge from removal-based Shapley values",
  "A silent scaling fault disabled 28 of 72 models; retraining confirmed the repair",
];
HIGHLIGHTS.forEach(h => { if (h.length > 85) throw new Error("Highlight too long: " + h); });

// ================================================================= ABSTRACT
const ABS = [
  ["Background", "Reduced-lead electrocardiogram (ECG) performance is usually reported by lead count. We asked how much lead identity, rather than number, determines deep-learning performance in unseen ECG sources."],
  ["Methods", `A lead-aware convolutional–Transformer classifier trained with random lead subsets was evaluated by leave-one-source-out validation across six PhysioNet Challenge sources (${int(K.n_records)} ECGs). All ${K.n_ckpt} checkpoints were audited. For five diagnoses (excluding two source–diagnosis cells with <50 positives), all 255 subsets of the eight independent leads were evaluated in each held-out source for three training seeds, with exact Shapley values of the area under the precision–recall curve (AUPRC) and patient-level bootstrap intervals.`],
  ["Results", `Median-absolute-deviation scaling of near-flat leads corrupted batch-normalization statistics in ${K.n_broken} checkpoints, mimicking training-seed variability. Re-estimating these statistics repaired all 18 main-model checkpoints, and models retrained with corrected preprocessing gave similar lead rankings (median Spearman ρ ${f(K.clean_rho_median)}). Lead identity explained more AUPRC variance than lead count for every diagnosis (median R^{2} gain ${range(DX.map(d => K[`r2_${d}_diff`]))}). In every seed, V1 was the most informative lead for complete right and left bundle-branch block and lead II for first-degree atrioventricular block; for normal sinus rhythm and premature atrial contractions, leads I and II were nearly tied. Cross-source agreement was strongest for right bundle-branch block (Kendall's *W* ${f(K.ex_CRBBB_W)}). Gradient-based attributions agreed poorly with Shapley values for bundle-branch blocks, and zero-filling distorted lead importance for sinus rhythm.`],
  ["Conclusions", "Reduced-lead ECG performance depends on which leads are kept, in patterns that mirror established criteria for conduction disorders. Removal-based attribution and functional audits of normalization statistics should accompany lead-subset benchmarks."],
];
const KEYWORDS = "Electrocardiography; Reduced-lead ECG; Lead selection; Shapley value; Explainable artificial intelligence; Batch normalization; Domain shift";
const absWords = wordCount(ABS.map(([h, t]) => h + " " + t));

// ================================================================= MAIN TEXT (built after title page)
const body = [];
const h1 = (t) => body.push(heading(t, 1)), h2 = (t) => body.push(heading(t, 2));
const p = (t, o) => body.push(M(t, o));

h1("1. Introduction");
p("The standard 12-lead electrocardiogram (ECG) records the heart's electrical activity through six frontal-plane limb leads and six transverse-plane precordial leads. Many settings record fewer: wearable and ambulatory monitors, emergency and pre-hospital devices, and recordings in which electrodes detach or are noisy. Deep-learning classifiers that accept any available subset of leads are therefore attractive, and the PhysioNet/Computing in Cardiology (CinC) Challenge 2021 established reduced-lead classification as a benchmark task {{reyna2021,reyna2022a}}. More recent models are designed to tolerate missing or corrupted leads {{nguyen2025,srivastava2025}}, and ECG foundation models are now benchmarked across datasets {{lunelli2026}}.");
p("Reduced-lead performance is nonetheless usually summarized by the number of leads retained, for example 12, 6, 4, 3, 2 or 1. Lead count is an incomplete description. The six limb leads are linear combinations of two of them (III = II − I, aVR = −(I + II)/2, aVL = I − II/2 and aVF = II − I/2), so the 12-lead ECG carries only eight independent channels, conventionally I, II and V1–V6 {{tomasic2014,vandeleur2020}}. Two lead sets of the same size can therefore carry very different information, and the criteria that clinicians use are themselves lead-specific: bundle-branch blocks are defined by QRS morphology in V1–V2 and the lateral leads {{surawicz2009}}, whereas P waves are conventionally assessed in leads II and V1 {{goldbergerbook}}.");
p("Previous work has approached lead identity from several directions. Comparisons of single leads and hand-picked subsets rank leads by stand-alone performance {{zhangd2021}}; greedy selection identifies compact subsets such as II, aVR, V1 and V4 {{lai2021}}; redundancy-aware input design trades information against duplication {{ramirez2024}}; and an exhaustive benchmark of all 4,094 non-empty proper lead subsets has recently mapped 12-lead reconstruction fidelity and downstream diagnostic accuracy {{zhangx2026}}. Attribution methods applied to 12-lead classifiers have linked model decisions to the leads named in diagnostic criteria {{zhangd2021,bender2023}}, and recent work introduced sanity checks for the faithfulness of post-hoc ECG attributions and showed dataset-wide alignment of attributions with cardiologists' decision rules {{wagner2024}}. Three questions remain open. First, gradient- and relevance-based attributions describe how a full 12-lead model weighs its inputs, not how much performance is lost when a lead is absent, and removing a lead from a model that was never trained without it moves the input outside the training distribution {{covert2021}}. Second, stand-alone and greedy rankings depend on which other leads are present, because leads share information. Third, most analyses use a single dataset, whereas performance and its determinants can change substantially between ECG sources {{reyna2022a,leinonen2024}}.");
p("A model trained with random lead subsets allows a cleaner experiment. Because every subset is a valid input that the model has seen during training, the held-out performance of each subset defines a cooperative game over the leads, and the Shapley value {{shapley1953}} assigns each lead its average marginal contribution across all subsets to which it could be added {{lundberg2017,covert2021}}. With eight independent leads, all 255 non-empty subsets can be evaluated directly, so the Shapley values are exact rather than sampled, and the variation in performance explained by which leads are present can be compared directly with the variation explained by how many.");
p("Lead-subset benchmarks also require trained models that behave reproducibly. Variation between training runs is a recognized source of unreliable comparisons in machine learning {{bouthillier2021}}, and silent pipeline errors can produce results that look plausible but are wrong {{kapoor2023}}. In a preliminary analysis of the models studied here, rankings of lead sets appeared to change markedly between training seeds. Before the lead analyses reported below, we therefore audited every checkpoint, and found that this apparent seed variability was caused by a preprocessing failure that corrupted BatchNorm statistics {{ioffe2015}} in more than a third of the checkpoints.");
p("This study makes five contributions:", { keepNext: true });
const CONTRIB = [
  `It identifies a silent interaction between per-lead robust scaling and BatchNorm that disabled ${K.n_broken} of ${K.n_ckpt} checkpoints while passing a file-completeness audit, shows that re-estimating BatchNorm statistics repairs the checkpoints without retraining, and confirms the repair by retraining with corrected preprocessing.`,
  "It shows that, once repaired, rankings of lead sets agree closely across training seeds and held-out sources.",
  "Using exact Shapley values over all 255 subsets of the eight independent leads, evaluated in six held-out sources and three training seeds with patient-level bootstrap intervals, it shows that which leads are retained explains more performance variation than how many, for each of the five diagnoses studied.",
  "It shows that the most informative leads follow established criteria for conduction disorders, V1 for bundle-branch blocks and lead II for first-degree atrioventricular block, consistently across seeds, whereas for sinus rhythm and premature atrial contractions leads I and II are nearly interchangeable.",
  "It shows that gradient-based attribution and zero-filling, common in attribution studies of fixed-lead models, can diverge from removal-based Shapley values.",
];
CONTRIB.forEach((t) => { MAIN_TEXTS.push(t); body.push(new Paragraph({ numbering: { reference: "contrib", level: 0 }, spacing: { after: 80, line: 360 }, children: H.runs(C.process(t)) })); });

h1("2. Materials and methods");
h2("2.1. Data sources and evaluation design");
p(`We used six ECG sources released with the PhysioNet/CinC Challenge 2021 {{reyna2021,reyna2022b,goldberger2000}}: Chapman–Shaoxing {{zheng2020sd}}, Ningbo {{zheng2020sr,zheng2022}}, CPSC 2018 {{liu2018}}, CPSC Extra and Georgia {{perezalday2020}}, and PTB-XL {{wagner2020}}, ${int(K.n_records)} recordings in total. Two small sources in the same release (PTB, 516 recordings; INCART, 74 recordings) were not used. All recordings were sampled at 500 Hz; most lasted 10 s, whereas CPSC 2018 and CPSC Extra recordings lasted 6–60 s {{liu2018}}. Recordings were labelled with SNOMED CT codes, which were mapped to the 26 scored classes of the Challenge after its four equivalence merges (left into complete left bundle-branch block, right into complete right bundle-branch block, supraventricular premature beats into premature atrial contractions, and ventricular premature beats into premature ventricular contractions) {{reyna2021}}.`);
p(`Evaluation followed a leave-one-source-out design (Fig. 1): in each of six folds, one source formed the test set and the other five formed the training and validation sets (Table 1). Within each training source, 10% of patients were assigned to validation by multilabel stratified sampling over the 26 classes {{sechidis2011}}, with a fixed random seed for each fold and source. Recording identifiers were disjoint across the training, validation and test sets of every fold. Patient identifiers were available only for PTB-XL (${int(K.ptbxl_records)} recordings from ${int(K.ptbxl_patients)} patients); in the other sources each recording was treated as its own patient, so repeated recordings of one person cannot be excluded there. Because the training and test sets of every fold came from different sources, no patient could appear in both; missing patient identifiers can affect only the width of within-source bootstrap intervals, which may then be somewhat too narrow.`);
p(`Lead analyses used the five diagnoses present in every test source: complete right bundle-branch block (CRBBB), complete left bundle-branch block (CLBBB), first-degree atrioventricular block (IAVB), normal sinus rhythm (NSR) and premature atrial contractions (PAC). Source–diagnosis cells with fewer than 50 positive recordings were excluded from these analyses, which removed CPSC Extra for NSR (${K.pos_cpsc_extra_NSR} positives) and CLBBB (${K.pos_cpsc_extra_CLBBB} positives). The threshold was fixed before the exhaustive evaluation was run.`);

// ---------- Table 1
body.push(tableTitle("**Table 1.** Leave-one-source-out partitions and test-set support for the five diagnoses."));
{
  const rows = FOLDS.map(fo => {
    const r = T1.find(x => x.fold === fo);
    return [SRC[fo], int(r.train), int(r.val), int(r.test),
      ...DX.map(d => `${int(r[`${d}_pos`])} (${f(r[`${d}_prev`], 1)})${EXCL.has(`${d}|${fo}`) ? "^{†}" : ""}`)];
  });
  body.push(table([["", { text: "Recordings, n", span: 3, rule: true }, { text: "Positive test recordings, n (%)", span: 5, rule: true }],
                   ["Held-out source", "Training", "Validation", "Test", "CRBBB", "CLBBB", "IAVB", "NSR", "PAC"]], rows,
    [1376, 830, 900, 820, 1020, 1020, 1020, 1020, 1020], { size: 16, margin: 45 }));
  body.push(tableNote("Each row is one fold: the named source is the test set, and the other five sources are split into training and validation sets. ^{†} Fewer than 50 positives; excluded from lead analyses. CRBBB, complete right bundle-branch block; CLBBB, complete left bundle-branch block; IAVB, first-degree atrioventricular block; NSR, normal sinus rhythm; PAC, premature atrial contractions."));
}

body.push(...figure(`${FIG}/Fig1_study_design.png`, 600, "**Fig. 1.** Study design. Six sources formed leave-one-source-out folds. A lead-aware classifier was trained with random lead subsets. An audit of all 72 checkpoints identified a normalization failure that corrupted BatchNorm statistics, which were re-estimated with clipped inputs and unchanged weights. Repaired ERM checkpoints were evaluated with a fixed suite of 27 lead sets and with all 255 subsets of the eight independent leads (three seeds each), and the repair was confirmed by retraining with corrected preprocessing on three folds. The diagram was drawn with Python (matplotlib) code drafted with Claude Opus 5.5 (Anthropic) and checked by the authors."));
h2("2.2. Signal preprocessing");
p("Signals were resampled to 250 Hz with polyphase filtering, truncated to their first 10 s or zero-padded at the end to 10 s (2,500 samples per lead), and then normalized lead by lead with a robust scale estimate:", { keepNext: true });
body.push(EQ1);
p("where *x* is one lead of one recording, *z* is its normalized version, MAD is the median absolute deviation {{rousseeuw1993}} and *ε* = 10^{−6}. The normalized signals were stored in a single-precision cache used for training, validation and testing. Because the MAD is zero whenever more than half of a lead's samples share one value, a lead that is flat for most of the recording receives a scale of about *ε*, and its remaining samples are amplified by several orders of magnitude. Section 3.1 shows that this occurred in the data.");

h2("2.3. Model");
p(`The classifier processes each available lead separately and then combines the leads with attention. A shared one-dimensional convolutional encoder (three residual blocks with 32, 64 and 128 channels, kernel sizes 7 and 5, stride 2 and BatchNorm after each convolution; ${K.n_bn_layers} BatchNorm layers in total) maps the 2,500 samples of each lead to a 128-dimensional vector by average pooling and a linear projection. A learned embedding of the lead's identity (I to V6) is added to this vector. The lead tokens and a learned summary token pass through two pre-norm Transformer encoder layers {{vaswani2017}} (four heads, feed-forward width 512, Gaussian error linear unit activation, dropout 0.1), with attention masked so that absent leads are ignored rather than zero-filled. Layer normalization and a linear layer applied to the summary token give 26 logits. The network has ${int(K.params_total)} parameters, including an auxiliary output head whose loss weight was zero in all runs.`);

h2("2.4. Training");
p("During training, every recording was presented with a random subset of leads, drawn afresh each time the recording was loaded: the number of leads was drawn uniformly from 1 to 12, and the leads were then drawn uniformly without replacement. Any subset evaluated later was therefore a type of input seen during training. Models were trained with binary cross-entropy over the 26 classes, AdamW {{loshchilov2019}} (learning rate 3 × 10^{−4}, weight decay 10^{−4}, no learning-rate schedule), gradient-norm clipping at 5, batch size 16 and 10 epochs. After each epoch, the macro-averaged area under the precision–recall curve (AUPRC) was computed on the validation set with all 12 leads (classes with at least one positive), and the checkpoint with the highest value was kept (minimum improvement 5 × 10^{−4}). Empirical risk minimization (ERM) was trained with three seeds (42, 123 and 2026) in each fold. The same pipeline was used to train three group-robust objectives {{sagawa2020}} with the same folds and seeds; these 54 checkpoints enter only the failure audit (Section 2.5), giving 72 checkpoints in total.");

h2("2.5. Checkpoint audit and repair of BatchNorm statistics");
p("An initial completeness audit had confirmed that all 72 runs produced checkpoints and test predictions. We added four functional checks (Supplementary Methods S1): (i) the validation macro-AUPRC of every epoch; (ii) the largest running variance stored in any BatchNorm layer of the selected checkpoint; (iii) the spread of predicted probabilities across test recordings, measured as the median across classes of the standard deviation across recordings; and (iv) a scan of the normalized cache recording the largest absolute value in each lead of each recording. For comparison, we also read the macro-AUPRC recorded on the training batches during training, when BatchNorm uses the statistics of each mini-batch. A checkpoint was classed as non-functional if its selected validation macro-AUPRC was below 0.20. This cut-off lies in an empty interval of the observed distribution (Section 3.1) and was set after inspecting it.");
p(`BatchNorm normalizes with the statistics of each mini-batch during training but with stored running averages at inference {{ioffe2015}}, so corrupted running averages can be replaced without altering any learned weight. For each checkpoint, we reset the running statistics of all BatchNorm layers and re-estimated them as cumulative, rather than exponential, averages over 400 training mini-batches (6,400 recordings) drawn with random lead subsets as in training, while every other parameter was held fixed {{wu2021,li2018}}. Inputs were clipped to ±200 normalized units during re-estimation and in every subsequent evaluation. The clip level was set from the cache scan: it lies above the largest per-lead maximum in the only source without extreme values (${f(K.scan_chapman_max, 0)}, Chapman–Shaoxing) and well above the 99th percentile of per-lead maxima in every source (${f(K.scan_p99_lo, 0)}–${f(K.scan_p99_hi, 0)}). Clipping altered ${int(K.clip_leads_gt_200)} leads in ${int(K.clip_records_gt_200)} recordings and used no label information. Clipped and unclipped re-estimation were first compared on six ERM checkpoints (four non-functional, two functional) using validation data only, and the clipped procedure was then applied to all 18 ERM checkpoints. Because each run had saved only the checkpoint selected under the corrupted statistics, the repaired runs use the originally selected epoch.`);

h2("2.6. Retraining with corrected preprocessing");
p("To test the repair directly, ERM was retrained with corrected preprocessing on three folds (CPSC 2018, PTB-XL and Georgia held out; seed 42), with the original configuration, model, optimizer and training schedule. The cached signals were reused, but as each recording was loaded, a lead was treated as missing if it was constant or if any normalized value exceeded ±200, and the remaining values were clipped to ±200; if every lead of a recording was invalid, the clipped leads were kept. BatchNorm statistics were not re-estimated (Supplementary Methods S5). The retrained models were evaluated with all 255 subsets (Section 2.8) and compared with the repaired checkpoints of the same folds and seed. Before these runs, we fixed the criteria for confirming the repair, which are reported here unchanged: the same leading lead for CRBBB, CLBBB and IAVB in each fold, a median Spearman ρ of at least 0.7 between clean and repaired Shapley vectors, a positive median R^{2} gain (Section 2.8) for every diagnosis, and eight-lead AUPRC within about 0.05.");

h2("2.7. Fixed suite of 27 lead sets");
p("Each repaired ERM checkpoint (6 folds × 3 seeds) was evaluated on its held-out source with 27 lead sets that were fixed in advance and identical for all runs: all 12 leads, the six limb leads, the six precordial leads, three conventional reduced sets (I + II; I + II + V2; II alone) and 21 randomly drawn sets, three each with 1, 2, 3, 4, 6, 9 and 11 leads (Supplementary Table S1). Performance for each diagnosis was summarized by AUPRC, computed as average precision with scikit-learn {{pedregosa2011}}; AUPRC is more informative than the area under the receiver operating characteristic curve (AUROC) when positives are rare {{saito2015}}.");
p("Agreement between rankings of the 26 incomplete lead sets was measured with Spearman's ρ after centring AUPRC within each lead-count stratum, so that the rankings reflect identity rather than count. We report the median ρ between seeds within a source (18 pairs per diagnosis) and between sources at the same seed label (45 pairs). To partition variation, AUPRC was expressed as retention relative to the matched full-12 result (same source, seed and diagnosis), and its sum of squares was divided into seven orthogonal components of the balanced source × lead set × seed design: source; lead count; lead identity within count; source × count; source × identity; seed offset within source; and seed × lead set (Supplementary Methods S2). The same analyses were run on the original checkpoints for comparison.");

h2("2.8. Exhaustive evaluation and Shapley attribution");
p("For the exhaustive analysis, all 18 repaired ERM checkpoints (6 folds × 3 seeds) were evaluated on their held-out sources with all 255 non-empty subsets of the eight independent leads, each presented to the model as those physical leads alone. For a diagnosis and source, let *v*(*S*) be the AUPRC obtained with lead subset *S*, averaged over the three seeds, and *v*(∅) the prevalence, which is the AUPRC of an uninformative classifier; because the Shapley value is linear in *v*, averaging AUPRC over seeds is equivalent to averaging the seeds' Shapley values. The Shapley value of lead *i* is", { keepNext: true });
body.push(EQ2);
p("where *N* is the set of *n* = 8 leads and *s* is the number of leads in *S*. The values sum to *v*(*N*) − *v*(∅), the AUPRC gained over prevalence with all eight leads; we report each *φ*_{*i*} in AUPRC units and as a share of that gain. Because the empty set enters each *φ*_{*i*} only through the term *S* = ∅, which has weight 1/8, another choice of *v*(∅) shifts every *φ*_{*i*} by the same amount: differences between leads, their ranks and their cross-source agreement do not depend on this choice. Redundancy between pairs of leads was summarized with the Shapley interaction index {{grabisch1999}} (Supplementary Methods S4), which is negative when two leads carry overlapping information.");
p("To compare lead identity with lead count, AUPRC across the 255 subsets of each source and diagnosis was regressed on (i) lead count as an eight-level factor and (ii) eight indicators of lead presence, two models with similar numbers of parameters (8 and 9). We report the median R^{2} across sources and the median difference. Agreement of lead importance across sources was measured with Kendall's coefficient of concordance *W* {{kendall1939}} on the per-source Shapley vectors, and the most informative lead was recomputed with each source left out in turn. Stability across training seeds was assessed with Kendall's *W* between the three seeds' Shapley vectors within each source, and by whether the pooled leading lead was the same for every seed. The stability criteria (the same pooled leading lead in all seeds for CRBBB, CLBBB and IAVB, and *W* ≥ 0.7 in most sources) were fixed before the seed-123 and seed-2026 evaluations were run.");

h2("2.9. Uncertainty and sensitivity analyses");
p(`Uncertainty due to the test sample was estimated with a patient-level bootstrap {{efron1993}}: ${int(K.boot_B)} resamples per source, in which patients (PTB-XL) or recordings (other sources) were drawn with replacement. For each resample, AUPRC was recomputed for all 255 subsets and five diagnoses using resampling weights, which is exactly equivalent to recomputing average precision on the resampled set (Supplementary Methods S3). Pooled estimates average the source-level values, and their bootstrap distributions were formed by averaging independent resamples across sources. The same resampled patients were used for all three seeds, so each bootstrap replicate of a seed-averaged statistic averages the seeds on identical resamples; the intervals therefore reflect uncertainty due to the test sample, and variation between seeds is reported separately. Intervals are 95% percentile intervals. Resampling used probabilities stored at half precision (largest difference from full-precision AUPRC ${f(K.boot_f16_max_abs_diff_perseed, 3)} for a single seed and ${f(K.boot_f16_max_abs_diff, 3)} after averaging over seeds; median ${f(K.boot_f16_median_abs_diff_perseed, 4)}), whereas point estimates use full-precision values. Sensitivity analyses repeated the attribution with AUROC, with *v*(∅) = 0.5, and with each source left out. The exhaustive design, the Shapley attribution and the cross-source agreement analysis were planned before the exhaustive inference was run; the R^{2} comparison, the interaction indices and the AUROC analysis were added after a first inspection of the results and are exploratory. The retraining with corrected preprocessing, the two additional seeds in the exhaustive evaluation and the comparison with gradient-based and occlusion attribution were added after internal review; criteria for the first two were fixed before the runs.`);

h2("2.10. Comparison with gradient-based and occlusion attribution");
p("To relate removal-based Shapley values to attribution methods used with fixed-lead models, we computed integrated gradients {{sundararajan2017}} (zero baseline, 16 steps) and gradient × input {{ancona2018}} of each diagnosis's logit for the repaired seed-42 models with all 12 leads, using up to 500 randomly sampled positive test recordings per source and diagnosis. Lead importance was the mean over recordings of the summed absolute attribution over time, expressed as a share over the eight independent leads, and was compared with the seed-42 Shapley values by Spearman's ρ. We also measured the AUPRC lost when each of the 12 leads was left out of the full input, either removed, as the model was trained to handle, or zero-filled, that is, replaced by a flat signal still presented as a recorded lead, as in occlusion analyses of fixed-lead models (Supplementary Methods S6). This comparison is exploratory.");

h2("2.11. Software and reproducibility");
p("Analyses used Python with PyTorch {{paszke2019}}, NumPy, pandas, SciPy and scikit-learn {{pedregosa2011}}. All reported numbers were regenerated by scripted analyses from the saved per-class results, predicted probabilities, training histories, checkpoints and cache-scan outputs, and the figures and tables in this article are produced directly from their outputs. Parts of the analysis code were drafted with the assistance of a large language model (Claude Opus 5.5, Anthropic); the code was reviewed and run by the authors, and its outputs were checked against independent recomputations. Reporting was informed by the TRIPOD+AI statement where applicable {{collins2024}}.");

// ================================================================= RESULTS
h1("3. Results");
h2(`3.1. A silent normalization failure disabled ${K.n_broken} of ${K.n_ckpt} checkpoints`);
p(`Validation performance during training sat mostly on a floor close to the value expected without any discrimination (the mean class prevalence of the validation sets, ${f(K.val_prev_floor_lo, 3)}–${f(K.val_prev_floor_hi, 3)}): ${K.epochs_below_0p10} of the ${K.epochs_total} epoch-level validation macro-AUPRC values (${f(100 * K.epochs_below_0p10 / K.epochs_total, 0)}%) were below 0.10. The remaining ${K.epochs_ge_0p10} epochs formed isolated spikes, never more than ${K.spike_longest_run === 2 ? "two" : K.spike_longest_run} consecutive epochs long and reaching up to ${f(K.spike_max)} (Fig. 2a; Supplementary Fig. S1). Selecting the best epoch kept a spike when one occurred. In ${K.runs_never_above_0p20} runs (${K.broken_per_method.erm} for each training objective), no epoch exceeded 0.20, and the selected checkpoint had a validation macro-AUPRC of ${f(K.broken_val_lo, 3)}–${f(K.broken_val_hi, 3)}; the other ${K.n_ckpt - K.n_broken} checkpoints scored ${f(K.gap_hi, 3)} or more, leaving an empty interval between the two groups. In ${K.runs_best_minus_last_gt_0p10} runs, validation macro-AUPRC fell by more than 0.10 between the selected and the final epoch.`);
p(`Non-functional checkpoints were distinguished by their BatchNorm statistics (Fig. 2b). Their largest running variance ranged from ${sci(K.broken_bnvar_min)} to ${sci(K.broken_bnvar_max)}, against ${f(K.working_bnvar_min, 1)}–${f(K.working_bnvar_max, 0)} in functional checkpoints, with no overlap (Spearman ρ with selected validation macro-AUPRC ${f(K.spearman_bnvar_val)} across all 72). Their predicted probabilities were almost constant across recordings (median standard deviation ${f(K.broken_sd_median, 4)}, maximum ${f(K.broken_sd_max, 3)}, against a median of ${f(K.working_sd_median, 3)} and a minimum of ${f(K.working_sd_min, 3)} in functional checkpoints), and their mean full-12 test AUROC over the five diagnoses was ${f(K.broken_auroc_lo)}–${f(K.broken_auroc_hi)}, against ${f(K.working_auroc_lo)}–${f(K.working_auroc_hi)}. Four earlier pilot runs of the same pipeline showed the same signature (largest running variance ≥ ${sci(K.pilot_bnvar_min)}; validation macro-AUPRC ≤ ${f(K.pilot_val_max)}) (Supplementary Table S2). By contrast, macro-AUPRC computed on the training batches during training, when BatchNorm normalizes with the statistics of each mini-batch, did not distinguish the two groups: in the final epoch it was ${f(K.trainmode_broken_lo)}–${f(K.trainmode_broken_hi)} (median ${f(K.trainmode_broken_median)}) in non-functional runs and ${f(K.trainmode_working_lo)}–${f(K.trainmode_working_hi)} (median ${f(K.trainmode_working_median)}) in functional runs. The learned weights were therefore largely intact, as retraining confirmed (Section 3.3); what failed were the running statistics used at inference.`);
p(`The cache scan located the cause (Supplementary Table S3). In ${K.scan_records_gt_1e3} recordings (${f(K.scan_records_pct, 2)}%), at least one lead contained normalized values above 10^{3}; across them, ${K.scan_leads_gt_1e3} leads exceeded 10^{3}, ${K.scan_leads_gt_1e5} exceeded 10^{5}, and the largest value was ${sci(K.scan_global_max)}. All 12 leads were affected in ${K.scan_records_all12} of these recordings and a single lead in ${K.scan_records_one}. They came from Georgia (${scanSrc.georgia}), Ningbo (${scanSrc.ningbo}), CPSC 2018 (${scanSrc.cpsc2018}), CPSC Extra (${scanSrc.cpsc_extra}) and PTB-XL (${scanSrc.ptbxl}) but not from Chapman–Shaoxing, whose largest normalized value in any lead was ${f(K.scan_chapman_max, 0)}; in every source the 99th percentile of per-lead maxima was ${f(K.scan_p99_lo, 0)}–${f(K.scan_p99_hi, 0)}. Such values arise from Eq. (1) when most of a lead's samples are identical. The training set of each fold contained ${K.exposure_train_lo}–${K.exposure_train_hi} affected recordings, on average one per ${f(K.batches_between_lo, 0)}–${f(K.batches_between_hi, 0)} mini-batches. A single such batch inflates BatchNorm's exponential running averages by many orders of magnitude, and the averages recover only after many clean batches, whereas training-mode batch statistics leave the gradient updates largely intact. Evaluation with the running averages therefore produced almost constant outputs unless an epoch happened to end after a long run of clean batches, which explains the sporadic spikes. In addition, ${int(K.scan_flat_leads)} leads (${f(100 * K.scan_flat_leads / K.scan_total_leads, 2)}%) were exactly constant and were presented to the model as recorded leads.`);
body.push(...figure(`${FIG}/Fig2_normalization_failure.png`, 600, "**Fig. 2.** Normalization failure and repair. (a) Validation macro-AUPRC by epoch for the 18 ERM runs; dots mark the selected epoch. Most epochs sit near the prevalence floor, with isolated spikes. (b) Largest BatchNorm running variance in each of the 72 selected checkpoints against its validation macro-AUPRC; the line marks 0.20. (c) Validation macro-AUPRC of the 18 ERM checkpoints before and after clipped re-estimation of BatchNorm statistics. Colours show whether the originally selected checkpoint was functional."));

h2("3.2. Re-estimating BatchNorm statistics repaired the checkpoints");
p(`In the pilot comparison, clipped re-estimation raised the four non-functional checkpoints to a validation macro-AUPRC of ${range(brk)}, whereas unclipped re-estimation left all six checkpoints non-functional (${f(K.p8_noclip_val_lo, 3)}–${f(K.p8_noclip_val_hi, 3)}; largest running variance ≥ ${sci(K.p8_noclip_bnvar_min)}) (Supplementary Table S4). Applied to all 18 ERM checkpoints, clipped re-estimation brought every run to ${f(K.p9_after_lo)}–${f(K.p9_after_hi)} (Fig. 2c; Supplementary Table S5): the ${K.p9_n_broken} non-functional runs rose from ${f(K.p9_broken_before_lo, 3)}–${f(K.p9_broken_before_hi, 3)} to ${f(K.p9_broken_after_lo, 3)}–${f(K.p9_broken_after_hi, 3)}, and functional runs changed by ${f(K.p9_working_delta_lo, 3)} to +${f(K.p9_working_delta_hi, 3)}. The largest running variance after repair was ${f(K.p9_recal_bnvar_max, 0)}. Within a source and diagnosis, the standard deviation of full-12 test AUPRC across seeds fell from a median of ${f(K.seedsd_orig_median, 3)} (maximum ${f(K.seedsd_orig_max, 3)}) to ${f(K.seedsd_recal_median, 3)} (maximum ${f(K.seedsd_recal_max, 3)}) (Supplementary Table S6). Table 2 gives full-12 performance after repair; mean AUPRC across sources ranged from ${f(K.full12_auprc_mean_PAC, 3)} for PAC to ${f(K.full12_auprc_mean_CRBBB, 3)} for CRBBB, and mean AUROC from ${f(K.full12_auroc_mean_PAC, 3)} to ${f(K.full12_auroc_mean_CRBBB, 3)}.`);
body.push(tableTitle("**Table 2.** Full-12 test performance after repair (ERM, mean of three seeds), AUPRC / AUROC."));
{
  const rows = FOLDS.map(fo => [SRC[fo], ...DX.map(d => { const r = T2.find(x => x.fold === fo && x.dx === d);
    return `${f(r.auprc_mean, 3)} / ${f(r.auroc_mean, 3)}${EXCL.has(`${d}|${fo}`) ? "^{†}" : ""}`; })]);
  rows.push(["Mean of included sources", ...DX.map(d => `${f(K[`full12_auprc_mean_${d}`], 3)} / ${f(K[`full12_auroc_mean_${d}`], 3)}`)]);
  body.push(table(["Held-out source", "CRBBB", "CLBBB", "IAVB", "NSR", "PAC"], rows, [2026, 1400, 1400, 1400, 1400, 1400]));
  body.push(tableNote("^{†} Fewer than 50 positives; excluded from the mean and from lead analyses. AUPRC depends on prevalence (Table 1)."));
}

h2("3.3. Retraining with corrected preprocessing confirmed the repair");
{
  const CR = csv(`${RES}/S_clean_vs_repaired.csv`);
  const folds3 = ["cpsc2018", "ptbxl", "georgia"].filter(fo => CR.some(r => r.fold === fo));
  const main = CR.filter(r => ["CRBBB", "CLBBB", "IAVB"].includes(r.dx));
  const miss = main.filter(r => r.top_clean !== r.top_repaired);
  const over = CR.filter(r => Math.abs(r.auprc8_clean - r.auprc8_repaired) > 0.05);
  const andJ = (a) => (a.length <= 1 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
  const num = (n) => ["zero", "one", "two", "three", "four", "five", "six"][n] || String(n);
  const lname = (l) => (l === "I" || l === "II" ? `lead ${l}` : l);
  const missTxt = miss.length === 0 ? "in every cell" :
    `in ${main.length - miss.length} of ${main.length} cells; the exception was ${miss.map(r => `${r.dx} in ${SRC[r.fold]}, where the repaired model ranked ${lname(r.top_repaired)} first and the clean model ${lname(r.top_clean)}${r.second_clean === r.top_repaired && r.second_repaired === r.top_clean ? ` (the same two leads ranked first and second in both models, with margins of ${f(r.margin_repaired, 3)} and ${f(r.margin_clean, 3)} AUPRC)` : ""}`).join("; ")}`;
  if (!(K.clean_rho_median >= 0.7 && DX.every(d => K[`clean_r2gain_${d}`] > 0))) throw new Error("clean-retrain criteria text fails");
  const exc = [];
  if (miss.length) exc.push(`the leading-lead criterion was missed in ${miss.length === 1 ? "one cell (above)" : `${miss.length} cells`}`);
  if (over.length) exc.push(`eight-lead AUPRC exceeded the 0.05 margin in ${over.length === 1 ? "one cell" : `${over.length} cells`}, in favour of the clean model (${over.map(r => `${r.dx} in ${SRC[r.fold]}, +${f(r.auprc8_clean - r.auprc8_repaired, 3)}`).join("; ")})`);
  const critTxt = exc.length === 0 ? "All criteria fixed in advance were met." :
    `Of the criteria fixed in advance, those on median ρ and R² gain were met in full; ${andJ(exc)}.`;
  p(`To test whether the extreme inputs had also affected the learned weights, ERM was retrained with corrected preprocessing on ${num(folds3.length)} folds (${andJ(folds3.map(fo => SRC[fo]))} held out; Section 2.6). All runs trained normally without any re-estimation: ${K.clean_epochs_below_0p10 === 0 ? `none of the ${10 * folds3.length} validation epochs fell below 0.10` : `${K.clean_epochs_below_0p10} of ${10 * folds3.length} validation epochs fell below 0.10`}, the selected validation macro-AUPRC was ${f(K.clean_val_lo, 3)}–${f(K.clean_val_hi, 3)}, and the largest BatchNorm running variance was ${f(K.clean_bnvar_lo, 1)}–${f(K.clean_bnvar_hi, 1)}. The corrected loader treated ${f(K.clean_train_leads_missing_pct, 1)}% of training leads as missing, in ${f(K.clean_train_records_any_missing_pct, 1)}% of training recordings.`);
  p(`The clean and repaired models gave similar lead attributions (Table 3; Supplementary Table S7). The median Spearman ρ between their Shapley vectors was ${f(K.clean_rho_median)} overall: ${f(K.clean_rho_CRBBB)} for CRBBB, ${f(K.clean_rho_CLBBB)} for CLBBB, ${f(K.clean_rho_IAVB)} for IAVB, ${f(K.clean_rho_NSR)} for NSR and ${f(K.clean_rho_PAC)} for PAC. The leading lead for CRBBB, CLBBB and IAVB matched ${missTxt}. In the clean models, lead presence again explained more AUPRC variance than lead count for every diagnosis (median gain ${range(DX.map(d => K[`clean_r2gain_${d}`]))}), and eight-lead AUPRC was slightly higher than in the repaired models (median difference +${f(K.clean_auprc_diff_median, 3)}; range ${f(K.clean_auprc_diff_lo, 3)} to +${f(K.clean_auprc_diff_hi, 3)}). ${critTxt} The extreme inputs therefore had at most a small effect on the learned weights and did not change the conclusions; the repaired checkpoints, available for all seeds and folds, are used in the remaining analyses.`);
  body.push(tableTitle("**Table 3.** Retraining with corrected preprocessing versus repaired checkpoints (ERM, seed 42; exhaustive 255-subset evaluation)."));
  const rows = DX.map(d => {
    const g = folds3.map(fo => CR.find(r => r.fold === fo && r.dx === d)).filter(Boolean);
    const med = (a) => { const s = [...a].sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
    return [d, `${g.length}`, f(med(g.map(r => r.spearman))),
      g.map(r => r.top_clean === r.top_repaired ? r.top_clean : `${r.top_clean}/${r.top_repaired}^{*}`).join(", "),
      `${f(med(g.map(r => r.r2_gain_clean)))} / ${f(med(g.map(r => r.r2_gain_repaired)))}`,
      `${med(g.map(r => r.auprc8_clean - r.auprc8_repaired)) >= 0 ? "+" : ""}${f(med(g.map(r => r.auprc8_clean - r.auprc8_repaired)), 3)}`];
  });
  body.push(table(["Diagnosis", "Folds", "Spearman ρ, clean vs repaired (median)", `Top lead by fold (${folds3.map(fo => SRC[fo]).join(", ")})`, "R^{2} gain, clean / repaired (median)", "Eight-lead AUPRC, clean − repaired (median)"],
    rows, [1150, 750, 1650, 2276, 1600, 1600], { size: 17, margin: 55 }));
  body.push(tableNote(`Clean models were retrained from scratch with constant or extreme leads treated as missing and inputs clipped to ±200 (Section 2.6); repaired models are the original checkpoints after BatchNorm re-estimation. ^{*} Clean/repaired leading lead where they differ. All three folds had at least 50 positives for every diagnosis.`));
}

h2("3.4. Apparent seed variability disappeared after repair");
p(`With the original checkpoints, rankings of the 26 incomplete lead sets agreed poorly between seeds within a source (median ρ ${range(within("original"))}), and seed-related components (seed offset plus seed × lead set) accounted for ${range(srel("original"), 1)}% of the variation in AUPRC retention, the largest share for every diagnosis. After repair, agreement between seeds rose to ${range(within("recalibrated"))} and agreement between sources to ${range(cross("recalibrated"))} (Table 4; Fig. 3a), and the seed-related share fell to ${range(srel("recalibrated"), 1)}%. For CRBBB, lead identity within a fixed lead count became the largest component (${f(r27("recalibrated", "CRBBB", "identity_within_count"), 1)}%, from ${f(r27("original", "CRBBB", "identity_within_count"), 1)}%), exceeding lead count (${f(r27("recalibrated", "CRBBB", "count"), 1)}%); for CLBBB the two were similar (${f(r27("recalibrated", "CLBBB", "identity_within_count"), 1)}% and ${f(r27("recalibrated", "CLBBB", "count"), 1)}%). For IAVB and PAC, lead count dominated (${f(r27("recalibrated", "IAVB", "count"), 1)}% and ${f(r27("recalibrated", "PAC", "count"), 1)}%), but identity within count still accounted for ${f(r27("recalibrated", "IAVB", "identity_within_count"), 1)}% and ${f(r27("recalibrated", "PAC", "identity_within_count"), 1)}%. NSR remained the least reproducible diagnosis: no component dominated, and seed × lead set still accounted for ${f(r27("recalibrated", "NSR", "seed_x_mask"), 1)}% (Fig. 3b; Supplementary Table S8). The instability of lead-set rankings between training runs seen with the original checkpoints was therefore an artefact of the normalization failure, not a property of the trained models.`);
body.push(tableTitle("**Table 4.** Ranking agreement and variance partition on the fixed suite of 27 lead sets, original → repaired checkpoints (ERM)."));
{
  const a = (v) => f(v), b = (v) => f(v, 1);
  const rows = DX.map(d => [d,
    `${a(r27("original", d, "within_seed"))} → ${a(r27("recalibrated", d, "within_seed"))}`,
    `${a(r27("original", d, "cross_seed"))} → ${a(r27("recalibrated", d, "cross_seed"))}`,
    `${b(r27("original", d, "count"))} → ${b(r27("recalibrated", d, "count"))}`,
    `${b(r27("original", d, "identity_within_count"))} → ${b(r27("recalibrated", d, "identity_within_count"))}`,
    `${b(seedRel("original", d))} → ${b(seedRel("recalibrated", d))}`,
    `${b(r27("original", d, "seed_x_mask"))} → ${b(r27("recalibrated", d, "seed_x_mask"))}`]);
  body.push(table([["", { text: "Median Spearman ρ", span: 2, rule: true }, { text: "Share of retention variance (%)", span: 4, rule: true }],
                   ["Diagnosis", "Seeds, same source", "Sources, same seed", "Lead count", "Identity within count", "Seed-related", "Seed × lead set"]],
    rows, [1100, 1300, 1300, 1250, 1450, 1300, 1326], { size: 17, margin: 55 }));
  body.push(tableNote("Rankings of the 26 incomplete lead sets after centring within lead count; 18 seed pairs and 45 source pairs per diagnosis (15 and 30 for CLBBB and NSR, which exclude CPSC Extra). Seed-related = seed offset + seed × lead set. All seven components are in Supplementary Table S8."));
}
body.push(...figure(`${FIG}/Fig3_reproducibility.png`, 600, "**Fig. 3.** Ranking agreement and variance partition before and after repair (fixed suite of 27 lead sets, ERM, three seeds). (a) Median Spearman ρ of count-adjusted rankings of the 26 incomplete lead sets, between seeds within a source (circles) and between sources at the same seed label (squares). (b) Partition of the sum of squares of AUPRC retention relative to full-12 into lead count, lead identity within count, source-related components (source, source × count, source × identity) and seed-related components (seed offset, seed × lead set). O, original checkpoints; R, after re-estimation. CPSC Extra is excluded for CLBBB and NSR."));

// ===== V8.1 block: Sections 3.5-3.8, Discussion, Limitations, Conclusions (spliced into build_manuscript_v81.js)
const ord = (d) => K[`ex_${d}_order`];
const joinAnd = (a) => (a.length <= 1 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a[a.length - 1]);
const others = (d) => Object.entries(K[`ex_${d}_top_each`]).filter(([, l]) => l !== K[`ex_${d}_top`]);
const LN = (l) => (l === "I" || l === "II" ? `lead ${l}` : l);
const NUMW = (n) => ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] || String(n);
const othersTxt = (d) => { const o = others(d); const t = LN(K[`ex_${d}_top`]); if (!o.length) return `${t} ranked first in every source`;
  const by = {}; o.forEach(([fo, l]) => (by[l] = by[l] || []).push(SRC[fo]));
  return `${t} ranked first in ${K[`ex_${d}_n_top_match`]} of ${K[`ex_${d}_n_src`]} sources (${Object.entries(by).map(([l, s]) => `${LN(l)} in ${joinAnd(s)}`).join("; ")})`; };
const losoTxt = (d) => { const ch = Object.entries(K[`ex_${d}_loso`]).filter(([, l]) => l !== K[`ex_${d}_top`]);
  return ch.length ? `remained first except when ${joinAnd(ch.map(([fo, l]) => `${SRC[fo]} was left out (${l === "I" || l === "II" ? "lead " + l : l} led)`))}` : "remained first whichever source was left out"; };
const ph = (d, l) => f(shap(d, l), 3);
const wW = (w) => (w >= 0.7 ? "strong" : w >= 0.5 ? "moderate" : "weak");
const seedTops = (d) => K[`seeds_${d}_tops`];
const seedTxt = (d) => `seed 42: ${seedTops(d)[0]}; seed 123: ${seedTops(d)[1]}; seed 2026: ${seedTops(d)[2]}`;
for (const d of ["CRBBB", "CLBBB", "IAVB"]) if (!K[`seeds_${d}_stable`]) throw new Error(`Seed stability statement fails for ${d}`);
if (K.ex_CRBBB_top !== "V1" || K.ex_CLBBB_top !== "V1" || K.ex_IAVB_top !== "II") throw new Error("Leading-lead statements no longer match");
if (!(new Set(ord("NSR").slice(0, 2)).has("I") && new Set(ord("NSR").slice(0, 2)).has("II"))) throw new Error("NSR I/II statement fails");
if (!(new Set(ord("PAC").slice(0, 2)).has("I") && new Set(ord("PAC").slice(0, 2)).has("II"))) throw new Error("PAC I/II statement fails");

h2("3.5. Which leads are present matters more than how many");
p(`In the exhaustive evaluation, with AUPRC averaged over the three training seeds, lead presence explained more of the variation in AUPRC across the 255 subsets than lead count for every diagnosis (Fig. 4c; Table 5). The median R^{2} rose from ${f(K.r2_CRBBB_count)} to ${f(K.r2_CRBBB_leads)} for CRBBB, from ${f(K.r2_CLBBB_count)} to ${f(K.r2_CLBBB_leads)} for CLBBB, from ${f(K.r2_IAVB_count)} to ${f(K.r2_IAVB_leads)} for IAVB, from ${f(K.r2_NSR_count)} to ${f(K.r2_NSR_leads)} for NSR and from ${f(K.r2_PAC_count)} to ${f(K.r2_PAC_leads)} for PAC, and the 95% interval for the gain excluded zero for ${DX.every(d => K[`r2_${d}_diff_ci`][0] > 0) ? "all five diagnoses" : `${DX.filter(d => K[`r2_${d}_diff_ci`][0] > 0).length} of five diagnoses`} (smallest lower limit ${f(minLoR2)}). The lead-presence model fitted better in ${nPos} of the ${nCells} source–diagnosis cells, with an interval excluding zero in ${nSig} (Supplementary Table S9). Combining count with lead presence raised the median R^{2} to ${range(DX.map(d => K[`r2_${d}_cl`]))}, and adding pairwise interactions raised it to ${range(DX.map(d => K[`r2_${d}_pair`]))}.`);
p(`The pattern is also visible directly (Fig. 4a,b). At a fixed number of leads, AUPRC varied across subsets by a median of ${f(K.spread_within_CRBBB, 3)} for CRBBB, ${f(K.spread_within_CLBBB, 3)} for CLBBB and ${f(K.spread_within_IAVB, 3)} for IAVB, whereas each lead added beyond the second raised mean AUPRC by a median of only ${f(Math.min(K.step_between_CRBBB, K.step_between_CLBBB, K.step_between_IAVB), 3)}–${f(Math.max(K.step_between_CRBBB, K.step_between_CLBBB, K.step_between_IAVB), 3)} for these diagnoses. The best two-lead subset outperformed ${pct(Math.min(...DX.map(d => K[`best2_beats_frac4_${d}`])), 0)}–${pct(Math.max(...DX.map(d => K[`best2_beats_frac4_${d}`])), 0)}% of four-lead subsets (median across sources). For CRBBB, V1 alone reached a mean AUPRC of ${f(K.single_CRBBB_V1, 3)}, compared with ${f(K.single_CRBBB_II, 3)} for lead II alone and ${f(K.basis8_auprc_CRBBB, 3)} for all eight leads; for IAVB, lead II alone reached ${f(K.single_IAVB_II, 3)} against ${f(K.basis8_auprc_IAVB, 3)} for all eight.`);
body.push(...figure(`${FIG}/Fig4_count_vs_identity.png`, 600, "**Fig. 4.** Lead identity versus lead count in the exhaustive evaluation (AUPRC averaged over three training seeds). (a, b) AUPRC of all 255 subsets of the eight independent leads for CRBBB (a) and IAVB (b), averaged over held-out sources, against the number of leads; colour shows whether V1 (a) or II (b) is present. Points are jittered horizontally. (c) Gain in R^{2} when AUPRC across subsets is explained by which leads are present rather than by lead count (median across sources, with 95% patient-level bootstrap interval); numbers give the median R^{2} of the two models."));

h2("3.6. Leads named in criteria for conduction disorders were most informative in every seed");
for (const d of ["CRBBB", "CLBBB", "IAVB"]) if (!(K[`seeds_${d}_nW07`] > K[`seeds_${d}_nsrc`] / 2)) throw new Error(`W-between-seeds criterion fails for ${d}`);
p(`The leading lead was the same in all three training seeds for CRBBB, CLBBB and IAVB, and Kendall's *W* between seeds was at least 0.7 in most sources for each, so the stability criteria fixed in advance were met (Table 5; Fig. 5a; Supplementary Fig. S2 and Tables S10 and S11). For CRBBB, V1 contributed ${f(K.ex_CRBBB_top_val, 3)} AUPRC (95% CI ${ci(K.ex_CRBBB_top_ci, 3)}; ${pct(share("CRBBB", "V1"))}% of the gain over prevalence), ahead of ${LN(ord("CRBBB")[1])} (${ph("CRBBB", ord("CRBBB")[1])}) and ${LN(ord("CRBBB")[2])} (${ph("CRBBB", ord("CRBBB")[2])}), while lead ${K.ex_CRBBB_lowest} contributed least (${ph("CRBBB", K.ex_CRBBB_lowest)}). V1 exceeded ${LN(ord("CRBBB")[1])} by ${f(K.ex_CRBBB_d12, 3)} (${ciB(K.ex_CRBBB_d12_ci, 3)}), and its advantage over the mean of the other seven leads had a 95% interval above zero ${K.ex_CRBBB_src_sig === 6 ? "in each of the six sources" : `in ${NUMW(K.ex_CRBBB_src_sig)} of the six sources`}. The CRBBB ordering was ${K.ex_CRBBB_W >= 0.7 ? "highly consistent" : wW(K.ex_CRBBB_W) + "ly consistent"} across sources (*W* = ${f(K.ex_CRBBB_W)}, ${ci(K.ex_CRBBB_W_ci)}; ${pW("CRBBB")}) and across seeds (median *W* between seeds ${f(K.seeds_CRBBB_medW)}, at least 0.7 in ${K.seeds_CRBBB_nW07} of ${K.seeds_CRBBB_nsrc} sources). V1 and ${LN(ord("CRBBB")[1])} were the two dominant leads: ${othersTxt("CRBBB")}, and V1 ${losoTxt("CRBBB")}. V1 also led for CLBBB (${f(K.ex_CLBBB_top_val, 3)}, ${ci(K.ex_CLBBB_top_ci, 3)}; ${pct(share("CLBBB", "V1"))}%), followed by ${joinAnd(ord("CLBBB").slice(1, 5).map(LN))}, with ${LN(K.ex_CLBBB_lowest)} last. V1 exceeded ${LN(ord("CLBBB")[1])} by ${f(K.ex_CLBBB_d12, 3)} (${ciB(K.ex_CLBBB_d12_ci, 3)}), but agreement across sources was ${wW(K.ex_CLBBB_W)} (*W* = ${f(K.ex_CLBBB_W)}, ${ci(K.ex_CLBBB_W_ci)}; ${pW("CLBBB")}); ${othersTxt("CLBBB")}.`);
p(`For IAVB, lead II ranked first in every seed (${f(K.ex_IAVB_top_val, 3)}, ${ci(K.ex_IAVB_top_ci, 3)}; ${pct(share("IAVB", "II"))}%), followed by ${LN(ord("IAVB")[1])} (${ph("IAVB", ord("IAVB")[1])}) and ${LN(ord("IAVB")[2])} (${ph("IAVB", ord("IAVB")[2])}); its margin over ${LN(ord("IAVB")[1])} was ${f(K.ex_IAVB_d12, 3)} (${ciB(K.ex_IAVB_d12_ci, 3)}), ${othersTxt("IAVB")}, and agreement across sources was ${wW(K.ex_IAVB_W)} (*W* = ${f(K.ex_IAVB_W)}, ${ci(K.ex_IAVB_W_ci)}; ${pW("IAVB")}). For NSR and PAC, no single lead was consistently most informative. For NSR, the leading lead differed between seeds (${seedTxt("NSR")}); averaged over seeds, leads ${ord("NSR")[0]} (${f(shap("NSR", ord("NSR")[0]), 4)}) and ${ord("NSR")[1]} (${f(shap("NSR", ord("NSR")[1]), 4)}) differed by ${f(K.ex_NSR_d12, 4)} (${ciB(K.ex_NSR_d12_ci, 4)}), agreement across seeds was ${wW(K.seeds_NSR_medW)} (median *W* ${f(K.seeds_NSR_medW)}) and agreement across sources ${wW(K.ex_NSR_W)} (*W* = ${f(K.ex_NSR_W)}; ${pW("NSR")}); lead ${K.ex_NSR_lowest} contributed least. For PAC, whose total gain over prevalence was small (mean ${f(K.ex_PAC_gain_mean, 3)} AUPRC), leads ${ord("PAC")[0]} (${f(shap("PAC", ord("PAC")[0]), 3)}) and ${ord("PAC")[1]} (${f(shap("PAC", ord("PAC")[1]), 3)}) were nearly tied (difference ${f(K.ex_PAC_d12, 3)}, ${ciB(K.ex_PAC_d12_ci, 3)}; ${seedTxt("PAC")}), and agreement across sources was ${wW(K.ex_PAC_W)} (*W* = ${f(K.ex_PAC_W)}; ${pW("PAC")}).`);
{
  const neg = DX.map(d => K[`int_${d}_n_neg_sig`]), posS = DX.map(d => K[`int_${d}_n_pos_sig`]);
  const pr = (d) => intr(d)[0].replace("-", " and ");
  const negTxt = neg.every(x => x === 28) ? "all 28 pairwise intervals lay below zero for every diagnosis" :
    DX.map((d, i) => `${neg[i]} of 28 intervals lay below zero for ${d}`).join(", ");
  const groups = []; DX.forEach(d => { const g = groups.find(x => x.pair === intr(d)[0]); g ? g.ds.push(d) : groups.push({ pair: intr(d)[0], ds: [d] }); });
  const pairName = (pr) => { const [a, b] = pr.split("-"); const lim = (x) => x === "I" || x === "II";
    return lim(a) && lim(b) ? `leads ${a} and ${b}` : `${LN(a)} and ${b}`; };
  const grpTxt = groups.map(g => `${pairName(g.pair)} for ${joinAnd(g.ds.map(d => `${d} (${f(intr(d)[1], 3)})`))}`);
  p(`Pairwise interaction indices were negative, indicating overlapping information: ${negTxt}${neg.every(x => x === 28) ? "" : posS.every(x => x === 0) ? ", and none lay above zero" : `, and ${posS.reduce((a, b) => a + b, 0)} lay above zero`}. Redundancy was greatest between the most informative leads: ${joinAnd(grpTxt)} (Supplementary Table S12).`);
}
body.push(tableTitle("**Table 5.** Exhaustive evaluation over all 255 subsets of the eight independent leads (ERM; AUPRC averaged over three training seeds per held-out source)."));
{
  const sect = (t) => [{ text: t, span: 6, italics: true, bold: false, align: AlignmentType.LEFT }];
  const row = (label, fn_) => [label, ...DX.map(fn_)];
  const rows = [
    sect("Lead identity versus lead count"),
    row("R^{2}, lead count", d => f(K[`r2_${d}_count`])),
    row("R^{2}, which leads are present", d => f(K[`r2_${d}_leads`])),
    row("Gain in R^{2}", d => f(K[`r2_${d}_diff`])),
    row("   95% CI", d => ci(K[`r2_${d}_diff_ci`])),
    row("Sources with a gain (CI above 0)", d => `${K[`r2_${d}_src_pos`]}/${K[`ex_${d}_n_src`]} (${K[`r2_${d}_src_sig`]})`),
    sect("Shapley attribution"),
    row("Most informative lead", d => `**${K[`ex_${d}_top`]}**`),
    row("*φ* of most informative lead", d => f(K[`ex_${d}_top_val`], 3)),
    row("   95% CI", d => ci(K[`ex_${d}_top_ci`], 3)),
    row("Share of AUPRC gain (%)", d => pct(share(d, K[`ex_${d}_top`]))),
    row("Second lead (*φ*)", d => `${K[`ex_${d}_second`]} (${f(K[`ex_${d}_second_val`], 3)})`),
    row("Difference, first − second", d => f(K[`ex_${d}_d12`], 3)),
    row("   95% CI", d => ciB(K[`ex_${d}_d12_ci`], 3)),
    sect("Agreement across training seeds"),
    row("Leading lead, seeds 42/123/2026", d => seedTops(d).join("/")),
    row("Kendall's *W* between seeds (median)", d => f(K[`seeds_${d}_medW`])),
    row("Sources with *W* ≥ 0.7", d => `${K[`seeds_${d}_nW07`]}/${K[`seeds_${d}_nsrc`]}`),
    sect("Agreement across held-out sources"),
    row("Kendall's *W*", d => f(K[`ex_${d}_W`])),
    row("   95% CI", d => ci(K[`ex_${d}_W_ci`])),
    row("Sources where it ranked first", d => `${K[`ex_${d}_n_top_match`]}/${K[`ex_${d}_n_src`]}`),
    row("Unchanged with one source left out", d => `${K[`ex_${d}_loso_stable`]}/${K[`ex_${d}_n_src`]}`),
  ];
  body.push(table(["", ...DX], rows, [2976, 1210, 1210, 1210, 1210, 1210], { size: 17, margin: 60 }));
  body.push(tableNote("R^{2}, median across sources of the share of AUPRC variance across the 255 subsets explained by lead count (eight-level factor) or by which leads are present (eight indicators). *φ*, Shapley value in AUPRC units, averaged over seeds and sources; share, percentage of the AUPRC gain over prevalence. Intervals are 95% percentile intervals from 1,000 patient-level bootstrap resamples per source, with the same resamples for all seeds; they reflect test-sample uncertainty, and agreement between seeds is shown separately. CLBBB and NSR exclude CPSC Extra (five sources)."));
}
body.push(...figure(`${FIG}/Fig5_shapley.png`, 600, "**Fig. 5.** Lead attribution (AUPRC averaged over three training seeds). (a) Shapley share of the AUPRC gain over prevalence for each lead and diagnosis, averaged over held-out sources; boxes mark the most informative lead. (b) Agreement of lead importance across sources (Kendall's *W* with 95% bootstrap interval); text gives the most informative lead and the number of sources in which it ranked first."));

h2("3.7. Gradient-based and occlusion attributions diverged from Shapley values");
{
  const G = (m, d, k) => K[`grad_${m}_${d}_${k}`];
  const bbbRho = ["CRBBB", "CLBBB"].flatMap(d => [G("ig", d, "rho"), G("gx", d, "rho")]);
  const pwRho = ["IAVB", "NSR", "PAC"].flatMap(d => [G("ig", d, "rho"), G("gx", d, "rho")]);
  if (!(Math.max(...bbbRho) < Math.min(...pwRho))) throw new Error("Gradient agreement contrast no longer holds");
  const rhoTxt = (ds) => joinAnd(ds.map(d => `${f(G("ig", d, "rho"))} and ${f(G("gx", d, "rho"))} for ${d}`));
  const topTxt = (d) => G("ig", d, "top") === G("gx", d, "top") ? `both methods ranked ${LN(G("ig", d, "top"))} first` :
    `integrated gradients ranked ${LN(G("ig", d, "top"))} first and gradient × input ${LN(G("gx", d, "top"))}`;
  p(`Gradient-based attributions of the same repaired models (seed 42) agreed with Shapley values for some diagnoses but not for others (Table 6; Supplementary Table S13). Spearman ρ between pooled gradient and Shapley vectors (integrated gradients and gradient × input, respectively) was ${rhoTxt(["IAVB", "NSR", "PAC"])}, but only ${rhoTxt(["CRBBB", "CLBBB"])}. For CRBBB, ${topTxt("CRBBB")}, whereas removal-based attribution ranked V1 first; for CLBBB, ${topTxt("CLBBB")}. Gradient methods also assigned ${pct(K.grad_derived_share_lo, 0)}–${pct(K.grad_derived_share_hi, 0)}% of their attribution to III, aVR, aVL and aVF, which carry no information beyond leads I and II.`);
  const ratio = K.loo_CRBBB_V1_shapley42 / K.loo_CRBBB_V1_mask;
  const nsrRatio = K.loo_NSR_mean_zero / K.loo_NSR_mean_mask;
  const morphRho = ["CRBBB", "CLBBB", "IAVB"].map(d => K[`loo_${d}_rho`]);
  p(`Removing a single lead from the full 12-lead input changed AUPRC little (median drop ${f(K.loo_median_mask, 4)}). Removing V1 lowered CRBBB AUPRC by ${f(K.loo_CRBBB_V1_mask, 3)} on average, about one-${["", "", "half", "third", "quarter", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"][Math.round(ratio)] || `${Math.round(ratio)}th`} of its seed-42 Shapley value (${f(K.loo_CRBBB_V1_shapley42, 3)}), because the remaining leads compensated. Zero-filling a lead, that is, presenting a flat signal as a recorded lead, gave leave-one-out profiles similar to removal for CRBBB, CLBBB and IAVB (ρ ${f(Math.min(...morphRho))}–${f(Math.max(...morphRho))}) but not for NSR (ρ = ${f(K.loo_NSR_rho)}) or PAC (ρ = ${f(K.loo_PAC_rho)}). For NSR, zero-filling lowered AUPRC on average about ${NUMW(Math.round(nsrRatio))} times as much as removal (mean drop ${f(K.loo_NSR_mean_zero, 4)} versus ${f(K.loo_NSR_mean_mask, 4)}); in CPSC 2018, zero-filling V2 reduced NSR AUPRC by ${f(K.loo_example_nsr_v2[0], 3)}, whereas removing it ${Math.abs(K.loo_example_nsr_v2[1]) < 0.0005 ? "left AUPRC unchanged" : `changed AUPRC by ${f(K.loo_example_nsr_v2[1], 3)}`} (Supplementary Table S14).`);
  body.push(tableTitle("**Table 6.** Removal-based Shapley values compared with gradient-based and occlusion attribution (ERM, seed 42)."));
  const LQ = csv(`${RES}/S_leave_one_out_mask_vs_zero.csv`);
  const meanDrop = (d, how) => LQ.filter(r => r.dx === d).reduce((a, r) => a + r[how], 0) / 12;
  const rows = DX.map(d => [d, K[`ex42_${d}_top`] || "", G("ig", d, "top"), G("gx", d, "top"),
    `${f(G("ig", d, "rho"))} / ${f(G("gx", d, "rho"))}`, f(K[`loo_${d}_rho`]), `${f(meanDrop(d, "mask"), 4)} / ${f(meanDrop(d, "zero"), 4)}`]);
  body.push(table(["Diagnosis", "Shapley top lead", "Integrated gradients top", "Gradient × input top", "ρ with Shapley (IG / G×I)", "ρ removal vs zero-fill", "Mean leave-one-out drop (removed / zero-filled)"],
    rows, [1100, 1050, 1200, 1200, 1450, 1200, 1826], { size: 16, margin: 45 }));
  body.push(tableNote("Gradient attributions: mean summed absolute attribution of the diagnosis logit over up to 500 positive test recordings per source, as shares over the eight independent leads, averaged over sources; Shapley top lead and ρ (Spearman correlation) refer to the same seed-42 models; three-seed results are in Table 5. Leave-one-out: AUPRC lost when one of the 12 leads is removed (masked) or zero-filled, averaged over leads and sources. CLBBB and NSR exclude CPSC Extra."));
}

h2("3.8. Sensitivity analyses");
{
  const changed = DX.filter(d => K[`ex_${d}_loso_stable`] !== K[`ex_${d}_n_src`]);
  const losoAll = changed.length === 0 ? "did not change the leading lead for any diagnosis" :
    `did not change the leading lead for ${joinAnd(DX.filter(d => !changed.includes(d)))}; for ${joinAnd(changed.map(d => `${d} it changed to ${joinAnd(Object.entries(K[`ex_${d}_loso`]).filter(([, l]) => l !== K[`ex_${d}_top`]).map(([fo, l]) => `${LN(l)} when ${SRC[fo]} was left out`))}`))}`;
  const same = DX.filter(d => K[`auroc_${d}_top3`][0] === K[`ex_${d}_top`] && d !== "CLBBB");
  const diff = DX.filter(d => K[`auroc_${d}_top3`][0] !== K[`ex_${d}_top`] && d !== "CLBBB");
  const audC = AUR.filter(r => r.dx === "CLBBB").map(r => r.share);
  p(`Leaving out each source in turn ${losoAll}. With AUROC in place of AUPRC, lead orderings were similar for ${joinAnd(DX.filter(d => d !== "CLBBB"))} (Spearman ρ between orderings ${joinAnd(DX.filter(d => d !== "CLBBB").map(d => f(K[`auroc_${d}_rho`])))}, respectively)${diff.length ? "; " : " "}${diff.length ? `the leading lead was unchanged for ${joinAnd(same)} and differed for ${joinAnd(diff.map(d => `${d} (${LN(K[`auroc_${d}_top3`][0])} with AUROC)`))}` : "and the leading lead was unchanged in each"} (Supplementary Table S15). For CLBBB, AUROC-based shares were nearly uniform (${pct(Math.min(...audC))}–${pct(Math.max(...audC))}%) because AUROC was close to its ceiling (${f(K.full12_auroc_lo_CLBBB)}–${f(K.full12_auroc_hi_CLBBB)} with all 12 leads), so the AUROC ordering carried little information (ρ = ${f(K.auroc_CLBBB_rho)}). Presenting the eight independent leads alone gave AUPRC within a median of ${f(K.basis8_vs_full12_median, 3)} of the full 12-lead input (range ${f(K.basis8_minus_full12_lo, 3)} to +${f(K.basis8_minus_full12_hi, 3)} across source–diagnosis cells, seed-averaged), supporting the eight-lead basis. For the ${K.xcheck_n_masks} lead sets shared by the exhaustive and fixed-suite evaluations, seed-42 AUPRC agreed to within ${sci(K.xcheck_max_abs)}.`);
}

// ================================================================= DISCUSSION
h1("4. Discussion");
h2("4.1. Principal findings");
p(`This study has three connected findings. First, a silent interaction between per-lead robust scaling and BatchNorm disabled ${f(100 * K.n_broken / K.n_ckpt, 0)}% of the trained checkpoints, passed a completeness audit and produced what looked like training-seed variability in lead-set rankings; re-estimating BatchNorm statistics repaired the checkpoints, and models retrained with corrected preprocessing confirmed the repair. Second, an exhaustive evaluation over all subsets of the eight independent leads, in six held-out sources and three training seeds, showed that which leads are present explains more performance variation than how many, and that the most informative leads for conduction disorders are those named in established diagnostic criteria. Third, gradient-based and occlusion attributions, applied to the same models, diverged from these removal-based results where the clinical answer is clearest.`);
h2("4.2. Lead identity, not lead count");
p(`Reduced-lead results are commonly reported by lead count, as in the lead configurations of the PhysioNet/CinC Challenge 2021 {{reyna2021}}. Our results show why this can mislead. At a fixed count, the choice of leads changed CRBBB AUPRC by about ${f(K.spread_within_CRBBB, 2)}, more than ten times the gain from adding one lead, and the best two-lead subset outperformed most four-lead subsets. A comparison of reduced-lead systems that matches lead counts but not lead identities can therefore reach opposite conclusions depending on which leads each system uses. We recommend that reduced-lead studies report the exact leads used, compare sets of equal size where possible and, when lead availability varies, report performance as a function of lead identity rather than averaged over sets of the same size.`);
if (K.spread_within_CRBBB / Math.max(K.step_between_CRBBB, 1e-9) <= 10) throw new Error("'more than ten times' no longer holds");
if (!(intr("CRBBB")[0] === "V1-V2" && intr("CLBBB")[0] === "V1-V2")) throw new Error("V1-V2 redundancy statement fails");
p("The Shapley value adds a quantity that stand-alone, greedy and leave-one-out rankings cannot provide. The stand-alone performance of a lead mixes its own information with information it shares with other leads, a greedy path depends on the order in which leads enter {{lai2021}}, and leaving one lead out of the full set measures almost nothing when other leads carry the same information, as our leave-one-out results show. The Shapley value averages a lead's contribution over every context, and the interaction indices show where contributions overlap. Redundancy was largest between the most informative leads, most strongly between V1 and V2 for both bundle-branch blocks. For reduced-lead design, this implies that a second lead adds most when it complements the first rather than neighbours it.");
if (ord("CRBBB")[1] !== "I" || 2 * K.ex_CRBBB_n_top_match !== K.ex_CRBBB_n_src || !others("CRBBB").every(([, l]) => l === "I")) throw new Error("CRBBB V1/I statement fails");
h2("4.3. Agreement with diagnostic criteria");
p(`The leading leads for conduction disorders correspond closely to clinical criteria. CRBBB is defined by an rsR′ pattern in V1–V2 with a wide terminal S wave in leads I and V6 {{surawicz2009}}, and CLBBB by broad, notched or slurred R waves in I, aVL, V5 and V6 {{surawicz2009}}, typically with a broad QS or rS complex in V1 {{goldbergerbook}}. The model's ordering for CRBBB (${ord("CRBBB").slice(0, 3).join(", ")}) and CLBBB (${ord("CLBBB").slice(0, 5).join(", ")}) follows these criteria. For CRBBB, the two dominant leads, V1 and lead I, are those in which the defining rsR′ pattern and the wide terminal S wave, respectively, are read; each ranked first in half of the sources, with V1 ahead on average. Lead II, which carries no defining criterion for either block, contributed least to both. For IAVB, a prolonged PR interval is conventionally read in lead II, where P waves are most clearly seen {{goldbergerbook}}, and lead II ranked first in every seed. For NSR and PAC, which depend on P-wave presence, timing or morphology, the two limb leads I and II were nearly interchangeable; both record atrial activity in the frontal plane, so a model can use either. Earlier gradient- and relevance-based analyses of 12-lead classifiers reported associations with diagnostic criteria {{zhangd2021,bender2023,wagner2024}}. Our results differ in kind: they measure the performance consequence of removing each lead, within the model's training distribution, and test whether the pattern holds across held-out sources and training seeds.`);
p(`Agreement across sources was ${joinAnd(["strong", "moderate", "weak"].map(c => [c, DX.filter(d => wW(K[`ex_${d}_W`]) === c)]).filter(([, ds]) => ds.length).map(([c, ds]) => `${c} for ${joinAnd(ds)}`))}. ${others("IAVB").every(([, l]) => l === "V1") ? `For IAVB, the disagreement lay between leads II and V1, the two leads in which P waves are conventionally assessed {{goldbergerbook}}: lead II ranked first in ${K.ex_IAVB_n_top_match} of ${K.ex_IAVB_n_src} sources and V1 in ${joinAnd(others("IAVB").map(([fo]) => SRC[fo]))}.` : `For IAVB, ${othersTxt("IAVB")}.`} For NSR and PAC, single leads contributed little (at most ${f(K.ex_NSR_top_val, 3)} and ${f(K.ex_PAC_top_val, 3)} AUPRC, against ${f(K.ex_CRBBB_top_val, 3)} for V1 in CRBBB), so small absolute differences determine their ranks. Label definitions and annotation practices also differ across the Challenge sources {{reyna2022a}}, and NSR prevalence ranged from ${f(K.nsr_prev_inc_lo, 1)}% (${SRC[K.nsr_prev_inc_lo_src]}) to ${f(K.nsr_prev_inc_hi, 1)}% (${SRC[K.nsr_prev_inc_hi_src]}) across the included sources (Table 1). Lead choices for rhythm diagnoses should therefore be validated in the target population, whereas the CRBBB ranking, led by V1 and lead I, appears to transfer.`);
h2("4.4. Removal-based versus gradient-based attribution");
p("Gradient-based attributions answer a different question from removal-based Shapley values. Gradients measure how sensitive the output is to small changes in each lead's signal with all leads present; Shapley values measure how much performance is lost, on average, when a lead is absent. The two agreed reasonably for IAVB, NSR and PAC but poorly for the bundle-branch blocks. For CRBBB, removal-based attribution placed V1, the lead showing the defining rsR′ pattern, first, whereas both gradient methods placed lead I first. Lead I also carries a criterion (the wide terminal S wave), so the gradient ranking is not implausible, but it does not identify the lead whose absence costs most. Gradients also spread credit across the derived limb leads, which carry no information of their own, because the network can read the same information from several inputs. Sanity checks for the faithfulness of post-hoc attributions have been proposed for ECG models {{wagner2024}}; removal-based attribution with a model trained for missing leads is faithful to performance by construction, at the price of requiring such a model and many evaluations.");
p("Zero-filling, the usual way of simulating a missing lead in models trained on a fixed lead set, was not equivalent to removal. For the morphology diagnoses the two gave similar leave-one-out profiles, but for NSR a flat line presented as a recorded lead lowered performance far more than the absence of that lead, possibly because a flat signal resembles an abnormal recording rather than an absent one. Occlusion-style lead importance in fixed-lead models may therefore partly reflect the model's response to an unfamiliar input rather than the information the lead carries {{covert2021}}.");
h2("4.5. A silent normalization failure");
p(`The failure shows how a reasonable preprocessing step can corrupt results without raising an error. Robust per-lead scaling is common in ECG pipelines because it removes amplitude differences between devices, and an additive *ε* of 10^{−6} is a common guard against division by zero. It does not protect against a scale estimate that is exactly zero, which the MAD returns whenever more than half of the samples are equal {{rousseeuw1993}}, as in leads that are flat for most of the recording. The resulting values were rare (${f(K.scan_records_pct, 2)}% of recordings) but large enough to dominate BatchNorm's exponential running averages, which can give inaccurate population statistics and unstable validation performance even under benign conditions {{wu2021}}. Training itself proceeded largely normally, because training uses batch statistics; only the stored inference statistics failed (Section 3.1). Retraining with corrected preprocessing gave slightly higher AUPRC (median +${f(K.clean_auprc_diff_median, 3)}), so the extreme inputs probably also cost a little accuracy during training, but they did not change which leads mattered. This combination explains why the failure was intermittent, why it resembled seed variability, and why re-estimating the statistics, a standard operation when inference statistics are unreliable or shifted {{wu2021,li2018}}, repaired the checkpoints.`);
p("The failure passed an audit that verified that every run had completed and produced valid files, and it was detected only through functional checks. We suggest that multi-source ECG pipelines (i) scan normalized inputs for extreme values; (ii) bound the scale estimate from below, for example with a minimum MAD in physical units, clip normalized values, or treat flat leads as missing; (iii) inspect the normalization statistics stored in saved checkpoints; and (iv) confirm that predictions vary across recordings and that validation curves rise above the prevalence floor. Normalization layers that do not rely on running averages, such as layer or group normalization, avoid the inference-time failure, although extreme inputs would still disturb training. More broadly, the episode supports treating run-to-run variability {{bouthillier2021}} and pipeline integrity {{kapoor2023}} as first-class concerns: an apparently interesting result of our preliminary analysis, that the model's reliance on particular leads changed between training runs, was an artefact.");

h1("5. Limitations");
p(`This study has limitations. All results concern one architecture, trained for 10 epochs with small batches. The main analyses use checkpoints repaired after training, whose epochs had been selected under corrupted statistics; retraining with corrected preprocessing gave similar lead rankings but covered only three folds and one seed. The bootstrap intervals reflect sampling of test recordings, and variation between the three training seeds is reported separately rather than combined into a single interval. The gradient and occlusion comparison used one seed, a zero baseline and absolute attributions; other baselines or signed attributions may rank leads differently, and some source–diagnosis cells contributed few positive recordings to it (as few as ${K.grad_min_records}). The clip level and the functional cut-off of 0.20 were set after inspecting the normalized cache and the distribution of validation scores, although both fell in clear gaps and neither used test labels. Removing a lead meant withholding its token from a model trained with random lead subsets; models trained on fixed lead sets, or methods that reconstruct missing leads, may weigh leads differently. The eight-lead basis assumes that the four derived limb leads add no information; with the trained models, adding them changed AUPRC by a median of ${f(K.basis8_vs_full12_median, 3)}. Only five diagnoses were present in every source, and two source–diagnosis cells were excluded for low support. Patient identifiers were available only for PTB-XL; this cannot cause leakage between training and test sets, which always came from different sources, but repeated recordings of one person in other sources may make within-source intervals somewhat too narrow. AUPRC depends on prevalence, which differed widely between sources; comparisons therefore emphasize contrasts within sources and Shapley shares. The group-robust checkpoints of the original programme were used only in the failure audit. Finally, the six held-out sources are separate hospital systems but were released together with harmonized labels; held-out evaluation across them is not external clinical validation, and the results describe model behaviour rather than clinically adequate reduced-lead systems.`);

h1("6. Conclusions");
p("In a classifier trained to accept any subset of leads and evaluated in six held-out sources, which ECG leads were present explained more of the variation in reduced-lead performance than how many were present. For conduction disorders, the most informative leads were those named in established criteria, V1 for bundle-branch blocks and lead II for first-degree atrioventricular block, consistently across training seeds, whereas for sinus rhythm and premature atrial contractions the limb leads I and II were nearly interchangeable. Agreement across sources was strongest for CRBBB and weaker for the other diagnoses, so lead choices for them should be checked in the target population. Gradient-based and occlusion attributions can diverge from removal-based Shapley values, so lead-importance claims should rest on what is lost when a lead is absent. Establishing these results required first detecting and repairing a silent normalization failure that had disabled more than a third of the trained models and masqueraded as training variability. Reduced-lead studies should report exact lead identities, and functional audits of preprocessing and normalization statistics should precede any lead-subset benchmark.");


// ================================================================= DECLARATIONS
const decl = [];
const dh = (t) => decl.push(heading(t, 2));
const dp = (t) => decl.push(P(t));
dh("CRediT authorship contribution statement");
dp("[To be completed by the authors, e.g.: **[Author 1]:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft. **[Author 2]:** Supervision, Writing – review & editing.]");
dh("Declaration of competing interest");
dp("The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. [Confirm or replace.]");
dh("Funding");
dp("[State all funding sources, or: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.]");
dh("Ethics statement");
dp("This study is a secondary analysis of de-identified ECG recordings that are publicly released through PhysioNet under their respective data-use conditions; no new data were collected. [Confirm whether institutional review or a formal exemption is required at the authors' institution.]");
dh("Data availability");
dp("All ECG recordings analysed in this study are publicly available from PhysioNet. Six of the eight sources of the PhysioNet/CinC Challenge 2021 training data were analysed (https://doi.org/10.13026/34va-7q14); the original Chapman–Shaoxing and Ningbo database is available at https://doi.org/10.13026/wgex-er52, and the PTB-XL recordings correspond to PTB-XL release 1.0.1 (21,837 recordings from 18,885 patients; https://doi.org/10.13026/x4td-x982). [Authors: confirm the release from which each source was downloaded.] Per-source Shapley values averaged over the three training seeds, with 95% confidence intervals (Supplementary Data 1), and the AUPRC and AUROC of all 255 lead subsets for the five diagnoses in all six held-out sources and all three training seeds (Supplementary Data 2) are provided with this article.");
dh("Code availability");
dp("[Repository URL and archived DOI (for example, Zenodo) to be added before submission. The release should include the preprocessing fix, the checkpoint audit, the BatchNorm re-estimation and the analysis scripts that produce every number in this article.]");
dh("Acknowledgements");
dp("[To be completed by the authors.]");
dh("Declaration of generative AI and AI-assisted technologies in the writing process");
dp("During the preparation of this work the authors used Claude Opus 5.5 (Anthropic) in order to draft analysis code and manuscript text and to assist with data analysis. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication. [Authors to review and edit this statement so that it accurately describes their use.]");

// ================================================================= REFERENCES
const refParas = [heading("References", 1)];
C.order.forEach((k, i) => refParas.push(new Paragraph({ spacing: { after: 80, line: 276 }, indent: { left: 560, hanging: 560 },
  children: H.runs(`[${i + 1}]\t${REF[k]}`, { size: 22 }) })));
const unused = Object.keys(REF).filter(k => !C.order.includes(k));
if (unused.length) console.log("WARNING unused references:", unused);

// ================================================================= ASSEMBLE
const mainWords = wordCount(MAIN_TEXTS);
const front = [...children,
  para(`**Word counts:** abstract ${absWords}; main text (Introduction to Conclusions, excluding tables, figure captions and references) ${int(mainWords)}. **Display items:** 5 figures, 6 tables; supplementary material in a separate file.`, { spacingBefore: 240 }),
  new Paragraph({ children: [new PageBreak()] }),
  heading("Highlights", 1),
  ...HIGHLIGHTS.map(t => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 80, line: 360 }, children: H.runs(t) })),
  new Paragraph({ children: [new PageBreak()] }),
  heading("Abstract", 1),
  ...ABS.map(([h, t]) => P(`**${h}:** ${t}`)),
  para(`**Keywords:** ${KEYWORDS}`, { spacingBefore: 120 }),
  new Paragraph({ children: [new PageBreak()] }),
];
const doc = new Document({
  creator: "Authors", title: TITLE,
  styles: { default: { document: { run: { font: H.FONT, size: H.BODY } } } },
  numbering: { config: [
    { reference: "contrib", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "(%1)", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 420 } } } }] },
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } },
      lineNumbers: { countBy: 1, restart: LineNumberRestartFormat.CONTINUOUS, distance: 300 } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, suppressLineNumbers: true, children: [new TextRun({ children: [PageNumber.CURRENT], font: H.FONT, size: 20 })] })] }) },
    children: [...front, ...body, ...decl, ...refParas],
  }],
});
Packer.toBuffer(doc).then(buf => {
  fs.mkdirSync("/home/claude/v81/out", { recursive: true });
  fs.writeFileSync("/home/claude/v81/out/ECG_V8.1_Manuscript.docx", buf);
  console.log("abstract words:", absWords, "| main text words:", mainWords, "| references:", C.order.length);
  HIGHLIGHTS.forEach(h => console.log(h.length, h));
  fs.writeFileSync("/home/claude/v81/out/_text_dump.json", JSON.stringify({ ABS, HIGHLIGHTS, MAIN_TEXTS, refs: C.order }, null, 1));
});
