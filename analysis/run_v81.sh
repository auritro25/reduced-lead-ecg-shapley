#!/bin/bash
# Full V8.1 FINAL pipeline (after the three-seed bootstrap files exist): analysis -> figures -> Word files -> checks
set -e
cd /home/claude/work
export V8_OUT=/home/claude/v81/results V8_FIG=/home/claude/v81/figures EX_CSV=/home/claude/ex3/ex.csv EX_SEEDS=42,123,2026 BOOT_PATTERN=/home/claude/ex3/boot_{f}.npz
mkdir -p $V8_OUT $V8_FIG /home/claude/v81/out
python3 make_seed_average.py   # seed-averaged exhaustive table (EX_CSV)
python3 v8_analysis.py
python3 v8_analysis_extra.py > /dev/null
python3 v8_supp_extra.py
python3 v81_extra_analysis.py > /tmp/v81_extra.log
python3 v82_ranking_comparison.py > /dev/null   # V8.2: ranking comparison and selection transfer
# Supplementary Data 2 with all three seeds
python3 - <<'PY'
import pandas as pd
E=pd.read_csv('/home/claude/v8/new/exhaustive255_3seeds.csv')
C={713427006:"CRBBB",733534002:"CLBBB",270492004:"IAVB",426783006:"NSR",284470004:"PAC"}
E=E[E.class_code.isin(C)].assign(dx=lambda d:d.class_code.map(C))
E[['seed','fold','dx','lead_names','lead_count','positives','n_records','prevalence','auprc','auroc']].sort_values(['seed','fold','dx','lead_count','lead_names']).to_csv('/home/claude/v81/results/SupplementaryData2_exhaustive255.csv',index=False)
print('Data 2 rows', len(E))
PY
python3 v8_figures.py 2>&1 | grep -v findfont | tail -2
node build_manuscript_v81.js > /tmp/build_ms.log && head -1 /tmp/build_ms.log
python3 postprocess_docx.py /home/claude/v81/out/ECG_V8.1_Manuscript.docx
node build_supplement_v81.js
python3 postprocess_docx.py /home/claude/v81/out/ECG_V8.1_Supplementary.docx
node build_highlights_v81.js > /dev/null
python3 postprocess_docx.py /home/claude/v81/out/Highlights.docx
node build_cover_letter_v81.js
python3 postprocess_docx.py /home/claude/v81/out/Cover_letter_DRAFT.docx
python3 verify_v81.py 2>/dev/null | tail -1
node build_tripod_v82.js && python3 postprocess_docx.py /home/claude/v81/out/TRIPOD-AI_checklist.docx
