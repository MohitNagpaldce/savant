from pathlib import Path
import sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
P=Path(__file__).resolve().parent.parent

from savant_bench import corpus as R
import os
D=Path(os.environ.get('SAVANT_OUTPUT_DIR','results'));D.mkdir(parents=True,exist_ok=True)
R.require_data()
fig,ax=plt.subplots(figsize=(10,3.5));ax.set_xlim(0,10);ax.set_ylim(0,3.5);ax.axis('off')
def box(x,y,w,h,text,color):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor='#274650'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
box(.1,2,2.5,1,'Held-out engine\nCalibration sweep + metrics','#dfedf0')
box(.1,.2,2.5,1,'Other engines\nTarget outcomes + calibration','#fff0d1')
box(3.5,2,2.6,1,'Raw model\nDecomposition + growth','#dfedf0')
box(3.5,.2,2.6,1,'Peer correction\nExclude engine across all pairs','#fff0d1')
box(7.1,1.1,2.6,1,'Target prediction\nCompare with held-out outcome','#d9ece4')
for start,end in [((2.7,2.5),(3.4,2.5)),((2.7,.7),(3.4,.7)),((6.2,2.5),(7.05,1.8)),((6.2,.7),(7.05,1.4))]:ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.5,'color':'#274650'})
fig.tight_layout();fig.savefig(D/'revised_framework.pdf');plt.close(fig)
eng=['qdrant','weaviate','faiss','pgvector','milvus'];fig,axs=plt.subplots(1,2,figsize=(11,3.5));x=np.arange(len(eng));w=.36
for j,ds in enumerate(['bigann10m','deep10m']):
 vals=[1e6*R.DATASETS[ds]['usd_hr']/(3600*R.QPS_AT_090[ds][e]) for e in eng]
 axs[0].bar(x+(j-.5)*w,vals,w,label=ds)
axs[0].set_xticks(x,eng,rotation=20);axs[0].set_ylabel('Compute USD per million queries');axs[0].set_title('(a) Single-client proxy, recall ≥ 0.90');axs[0].legend(fontsize=8)
beng=['pgvector','chroma','weaviate','qdrant','milvus','lancedb','faiss'];vals=[R.BUILD_S['deep10m'][e]*R.DATASETS['deep10m']['usd_hr']/3600 for e in beng]
axs[1].bar(beng,vals,color='#176b78');axs[1].set_yscale('log');axs[1].tick_params(axis='x',rotation=30);axs[1].set_ylabel('Compute USD per index build');axs[1].set_title('(b) Deep-10M measured build cost')
fig.tight_layout();fig.savefig(D/'revised_cost.pdf');plt.close(fig)
print('Revised framework and cost figures generated.')
