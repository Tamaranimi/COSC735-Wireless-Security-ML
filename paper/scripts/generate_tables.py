from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'tables'
OUT.mkdir(exist_ok=True)
ROW_END = r'\\'

def esc(s):
    return str(s).replace('&', r'\&').replace('_', r'\_')

s = pd.read_csv(ROOT/'results'/'split_summary.csv')
lines=[r'\begin{tabular}{lrrrrr}',r'\toprule','Partition & Rows & Normal & Evil Twin & Rogue AP & Source Files ' + ROW_END,r'\midrule']
for _,x in s.iterrows():
    lines.append(f"{esc(x.partition)} & {x.rows:,} & {x.normal:,} & {x.evil_twin:,} & {x.rogue_ap:,} & {x.source_files:,} " + ROW_END)
lines += [r'\bottomrule',r'\end{tabular}']
(OUT/'table_split.tex').write_text('\n'.join(lines),encoding='utf-8')

r = pd.read_csv(ROOT/'results'/'final_test_results.csv')
lines=[r'\begin{tabular}{lrrrrr}',r'\toprule','Model & Features & Accuracy & Macro F1 & Macro FPR & Latency (ms/sample) ' + ROW_END,r'\midrule']
for _,x in r.iterrows():
    lines.append(f"{esc(x.model)} & {int(x.features)} & {x.accuracy:.6f} & {x.macro_f1:.6f} & {x.macro_fpr:.6f} & {x.latency_ms_per_sample:.6f} " + ROW_END)
lines += [r'\bottomrule',r'\end{tabular}']
(OUT/'table_results.tex').write_text('\n'.join(lines),encoding='utf-8')

c = pd.read_csv(ROOT/'results'/'confusion_matrices.csv')
lines=[r'\begin{tabular}{llrrr}',r'\toprule','Model & Actual & Pred. Evil Twin & Pred. Normal & Pred. Rogue AP ' + ROW_END,r'\midrule']
for _,x in c.iterrows():
    lines.append(f"{esc(x.model)} & {esc(x.actual_class)} & {x.pred_evil_twin:,} & {x.pred_normal:,} & {x.pred_rogue_ap:,} " + ROW_END)
lines += [r'\bottomrule',r'\end{tabular}']
(OUT/'table_confusion_matrices.tex').write_text('\n'.join(lines),encoding='utf-8')

# Full-to-reduced change summary
pairs=[('RF','RF Full','RF Reduced'),('KNN','KNN Full','KNN Reduced'),('CNN','CNN Full','CNN Reduced')]
rows=[]
for fam,full_name,red_name in pairs:
    full=r[r['model']==full_name].iloc[0]
    red=r[r['model']==red_name].iloc[0]
    rows.append((fam,
                 (full.features-red.features)/full.features*100,
                 red.macro_f1-full.macro_f1,
                 (full.macro_fpr-red.macro_fpr)/full.macro_fpr*100,
                 (full.latency_ms_per_sample-red.latency_ms_per_sample)/full.latency_ms_per_sample*100))
lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Family & Feature Reduction (\%) & $\Delta$ Macro F1 & FPR Reduction (\%) & Latency Reduction (\%) ' + ROW_END,r'\midrule']
for fam,fr,df1,ffpr,flat in rows:
    lines.append(f"{fam} & {fr:.2f} & {df1:+.6f} & {ffpr:.1f} & {flat:.1f} " + ROW_END)
lines += [r'\bottomrule',r'\end{tabular}']
(OUT/'table_reduction_effects.tex').write_text('\n'.join(lines),encoding='utf-8')

# Ordered selected features
sf=pd.read_csv(ROOT/'results'/'selected_features.csv')
lines=[r'\begin{longtable}{rl}',r'\toprule','Rank & Selected Feature ' + ROW_END,r'\midrule',r'\endfirsthead',r'\toprule','Rank & Selected Feature ' + ROW_END,r'\midrule',r'\endhead']
for _,x in sf.iterrows():
    lines.append(f"{int(x['rank'])} & {esc(x['feature'])} " + ROW_END)
lines += [r'\bottomrule',r'\end{longtable}']
(OUT/'table_selected_features.tex').write_text('\n'.join(lines),encoding='utf-8')
