import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
df = pd.read_csv("stepA_results.csv")
TRIALS=300; N_INN=2000+5  # innocents per trial = total - c
w = df.groupby(["coalition_c","code_length_m","erase_rate"]).agg(
    catch=("catch_rate","min"), fa=("false_accusation_rate","max")).reset_index()
print(w.to_string(index=False))
# pooled false accusations: rate*innocents_tested per row
df["inn"]=TRIALS*(2005-df.coalition_c)
df["fa_n"]=(df.false_accusation_rate*df.inn).round()
k=df.fa_n.sum(); n=df.inn.sum()
from scipy.stats import beta
print("pooled false accusations",int(k),"of",int(n),"rate",k/n,"95% upper",beta.ppf(0.975,k+1,n-k))
print("max per-setting fa", df.false_accusation_rate.max())

cols={1:"#257de0",2:"#f47230",3:"#00b894",5:"#f2a600"}
marks={1:"o",2:"s",3:"^",5:"D"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
for ax,e,title in zip(axes,[0.0,0.3],["(a) No paraphrasing","(b) 30% of marks erased"]):
    ax.axhline(0.95,color="#999999",lw=1,ls=(0,(4,3)),zorder=1)
    for c in [1,2,3,5]:
        s=w[(w.coalition_c==c)&(w.erase_rate==e)]
        ax.plot(s.code_length_m,s["catch"],color=cols[c],lw=2,marker=marks[c],ms=6,
                markeredgecolor="white",markeredgewidth=1,label=f"c = {c}",zorder=3)
    ax.set_xscale("log",base=2); ax.set_xticks([64,128,256,512,1024]); ax.set_xticklabels(["64","128","256","512","1024"])
    ax.set_title(title,loc="left",fontsize=9.5,color="#191919")
    ax.set_xlabel("Code length m (marks per copy)",color="#666666")
    ax.grid(axis="y",color="#e6e6e6",lw=0.8); ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    for sp in ["left","bottom"]: ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#666666")
    ax.set_ylim(-0.03,1.05)
axes[0].set_ylabel("Catch rate (worst strategy)",color="#666666")
axes[0].text(70,0.905,"95% target",fontsize=8,color="#666666")
axes[1].legend(title="Colluders",frameon=False,loc="lower right",fontsize=8,title_fontsize=8)
fig.tight_layout()
fig.savefig("fig_tardos_catch_rate.pdf"); fig.savefig("fig_tardos_catch_rate.png",dpi=300)
