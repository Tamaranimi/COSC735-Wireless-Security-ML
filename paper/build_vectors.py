from pathlib import Path
import re, subprocess, sys, csv
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
out=R/'vector'; out.mkdir(exist_ok=True)
subprocess.run([sys.executable,str(R/'build_tables.py')],check=True)
s=(R/'table_source.tex').read_text(); pre=s.split(r'\begin{document}')[0]
blocks=re.findall(r'\\begingroup\\small\\setlength\{\\tabcolsep\}\{4pt\}\\begin\{longtable\}.*?\\end\{longtable\}\\endgroup',s,re.S)
ids=['1','2','3','4','5','C1','E1','H1','H2','I1']; assert len(blocks)==len(ids)

with (R/'evidence/original/AWID3_selected_features.csv').open() as f:
    selected=list(csv.DictReader(f))
assert [int(r['Rank']) for r in selected]==list(range(1,29))
rows_tex='\n'.join(r['Rank']+' & '+r['Feature'].replace('_',r'\_')+r' \\' for r in selected)
blocks[5]=r'''\begingroup\small\setlength{\tabcolsep}{4pt}\begin{longtable}{@{}rp{.84\linewidth}@{}}
\caption*{\textbf{Table C1: Complete ordered 28-feature selected representation}}\\
\toprule Rank & Selected encoded feature \\ \midrule
\endhead
\bottomrule\endlastfoot
'''+rows_tex+r'\end{longtable}\endgroup'

tex=pre+r'\geometry{paperwidth=8.5in,paperheight=18in,margin=1in}\begin{document}\pagestyle{empty}'+'\n'+('\n'+r'\clearpage'+'\n').join(blocks)+r'\end{document}'
(R/'vector_tables.tex').write_text(tex)
for cmd in [['pdflatex','-interaction=nonstopmode','-halt-on-error','vector_tables.tex'],['biber','vector_tables'],['pdflatex','-interaction=nonstopmode','-halt-on-error','vector_tables.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','vector_tables.tex']]:
    subprocess.run(cmd,cwd=R,check=True,stdout=subprocess.DEVNULL)
d=fitz.open(R/'vector_tables.pdf'); assert len(d)==10,len(d)
for p,i in zip(d,ids):
    rects=[fitz.Rect(b[:4]) for b in p.get_text('blocks')]+[x['rect'] for x in p.get_drawings()]; box=rects[0]
    for b in rects[1:]: box|=b
    box=fitz.Rect(box.x0-5,box.y0-5,box.x1+5,box.y1+5)&p.rect
    new=fitz.open(); q=new.new_page(width=box.width,height=box.height); q.show_pdf_page(q.rect,d,p.number,clip=box); new.save(out/f'Table_{i}.pdf')
with (R/'evidence/original/AWID3_FINAL_TEST_RESULTS.csv').open() as f: rows=list(csv.DictReader(f))
plt.rcParams['pdf.fonttype']=42
fig,ax=plt.subplots(figsize=(7,4.6))
for a,b in zip(rows[::2],rows[1::2]):
    x=100*(1-float(b['Latency_Per_Sample_ms'])/float(a['Latency_Per_Sample_ms'])); y=float(b['Macro_F1'])-float(a['Macro_F1']); ax.scatter(x,y); ax.annotate(a['Model'].split()[0],(x,y),xytext=(6,4),textcoords='offset points')
ax.set(title='Effect of Feature Reduction by Model Family',xlabel='Latency reduction (%)',ylabel='Macro F1 improvement (reduced − full)'); ax.grid(alpha=.2); ax.margins(.15); fig.tight_layout(); fig.savefig(out/'Figure_1.pdf'); plt.close(fig)
for i,key,title,ylabel in [(2,'Latency_Per_Sample_ms','Inference Latency: Full vs Reduced Feature Sets','Latency per Sample (ms)'),(3,'Macro_FPR','Macro False-Positive Rate: Full vs Reduced Feature Sets','Macro False-Positive Rate')]:
    fig,ax=plt.subplots(figsize=(7,4.2)); vals=[float(r[key]) for r in rows]; bars=ax.bar([r['Model'] for r in rows],vals); ax.bar_label(bars,fmt='%.6f',fontsize=8,padding=3); ax.set(title=title,ylabel=ylabel,xlabel='Model Configuration'); ax.tick_params(axis='x',rotation=28); ax.set_ylim(0,max(vals)*1.13); fig.tight_layout(); fig.savefig(out/f'Figure_{i}.pdf'); plt.close(fig)
for p in sorted(out.glob('*.pdf')):
    with fitz.open(p) as doc:
        assert len(doc)==1 and not doc[0].get_images() and doc[0].get_text().strip(); print(p.name,doc[0].rect)
