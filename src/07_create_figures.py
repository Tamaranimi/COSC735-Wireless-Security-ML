from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from run_paths import run_root, REPO
ROOT = run_root()
df=pd.read_csv(ROOT/'AWID3_FINAL_TEST_RESULTS.csv')

def chart(column,ylabel,title,filename,ylim=None):
    fig,ax=plt.subplots(figsize=(10,6)); ax.bar(df['Model'],df[column]); ax.set_xlabel('Model Configuration'); ax.set_ylabel(ylabel); ax.set_title(title)
    if ylim: ax.set_ylim(*ylim)
    ax.tick_params(axis='x',rotation=25)
    for bar,value in zip(ax.patches,df[column]): ax.annotate(f'{value:.6f}',(bar.get_x()+bar.get_width()/2,bar.get_height()),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT/filename,dpi=300,bbox_inches='tight'); plt.close(fig)

chart('Macro_F1','Macro F1-Score','Macro F1-Score: Full vs Reduced Feature Sets','Figure_1_Macro_F1_Final.png',(0.95,1.002))
chart('Latency_Per_Sample_ms','Latency per Sample (ms)','Inference Latency: Full vs Reduced Feature Sets','Figure_2_Inference_Latency_Final.png')
chart('Macro_FPR','Macro False-Positive Rate','Macro False-Positive Rate: Full vs Reduced Feature Sets','Figure_3_Macro_FPR_Final.png')
