from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = pd.read_csv(ROOT / 'results' / 'final_test_results.csv')
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

plots = [
    ('macro_f1','Macro F1-Score: Full vs Reduced Feature Sets','Macro F1-Score','figure_macro_f1'),
    ('latency_ms_per_sample','Inference Latency: Full vs Reduced Feature Sets','Latency per Sample (ms)','figure_latency'),
    ('macro_fpr','Macro False-Positive Rate: Full vs Reduced Feature Sets','Macro False-Positive Rate','figure_macro_fpr'),
]

for col,title,ylabel,stem in plots:
    fig, ax = plt.subplots(figsize=(7.0,4.2))
    vals = DATA[col]
    bars = ax.bar(DATA['model'], vals)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Model Configuration')
    ax.tick_params(axis='x', rotation=28)
    if col == 'macro_f1':
        ax.set_ylim(0.95, 1.001)
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height(), f'{v:.6f}', ha='center', va='bottom', fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{stem}.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
