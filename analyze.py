# -*- coding: utf-8 -*-
"""Стилометрия авторства «Сна в красном тереме»: Burrows' Delta, 1000 MFW, Ward.
Основная настройка MFW=1000 (чистое деление ветви ХЛМ на 1–80 / 81–120);
устойчивость проверяется на 100–2000 MFW."""
import re, json, os
import numpy as np
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
from sklearn.manifold import MDS
from sklearn.metrics import adjusted_rand_score

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(BASE, "corpus")
FIGS = os.path.join(BASE, "figs")
os.makedirs(FIGS, exist_ok=True)

HANZI = re.compile(r"[一-鿿〇]")
CHAP_RE = re.compile(r"^第[一二三四五六七八九十百零〇两]+回", re.M)
NOVELS = [
    ("红楼梦.txt",  "Сон в красном тереме", "ХЛМ", 120),
    ("三国演义.txt", "Троецарствие",        "ТЦ",  120),
    ("水浒传.txt",  "Речные заводи",        "РЗ",  120),
    ("西游记.txt",  "Путешествие на Запад",  "ПЗ",  100),
    ("儒林外史.txt", "Неофиц. история конфуцианцев", "НИК", 56),
]

def load_chapters(fname):
    with open(os.path.join(CORPUS, fname), encoding="utf-8") as f:
        text = f.read()
    marks = list(CHAP_RE.finditer(text))
    return [text[m.end():(marks[i+1].start() if i+1 < len(marks) else len(text))]
            for i, m in enumerate(marks)]

def hanzi_freqs(text):
    chars = HANZI.findall(text)
    return Counter(chars), len(chars)

blocks = []
raw_chapters = {}
for fname, rname, code, expect in NOVELS:
    chs = load_chapters(fname)
    assert len(chs) == expect, f"{fname}: {len(chs)} != {expect}"
    raw_chapters[code] = chs
    chunks, i = [], 0
    while i < len(chs):
        take = 5
        if len(chs) - i == 6:   # остаток из 6 глав -> один блок (儒林外史 56回)
            take = 6
        chunks.append("".join(chs[i:i+take])); i += take
    for k, chunk in enumerate(chunks):
        c, total = hanzi_freqs(chunk)
        blocks.append({"code": code, "b": k+1, "freqs": c, "total": total})
N = len(blocks)
print("blocks per novel:", {c: sum(1 for b in blocks if b["code"]==c) for _,_,c,_ in NOVELS}, "total:", N)

def mfw_list(n):
    c = Counter()
    for b in blocks: c.update(b["freqs"])
    return [w for w,_ in c.most_common(n)]
def zmat(bl, mfw):
    M = np.array([[b["freqs"].get(w,0)/b["total"] for w in mfw] for b in bl])
    mu, sd = M.mean(axis=0), M.std(axis=0, ddof=1); sd[sd==0]=1e-12
    return (M-mu)/sd
def dmat(Z): return np.array([np.abs(Z-Z[i]).mean(axis=1) for i in range(Z.shape[0])])

GROUP_LABELS = ["ХЛМ-A (1–80)", "ХЛМ-B (81–120)", "ТЦ", "РЗ", "ПЗ", "НИК"]
def group_of(b):
    if b["code"]=="ХЛМ":
        return "ХЛМ-A (1–80)" if (b["b"]-1)*5+1 <= 80 else "ХЛМ-B (81–120)"
    return b["code"]
groups = [group_of(b) for b in blocks]
COLORS = {"ХЛМ-A (1–80)": "#c0392b", "ХЛМ-B (81–120)": "#e67e22",
          "ТЦ": "#2c5f8a", "РЗ": "#1e8449", "ПЗ": "#7d3c98", "НИК": "#795548"}

MFW_N = 1000
mfw = mfw_list(MFW_N)
Z = zmat(blocks, mfw); D = dmat(Z)
L = linkage(squareform(D), method="ward")

# ---- Ветвь ХЛМ: чистота деления ----
children = {i: {i} for i in range(N)}
for row,(a,b,dist,cnt) in enumerate(L):
    children[N+row] = children[int(a)] | children[int(b)]
hlm_set = {i for i,b in enumerate(blocks) if b["code"]=="ХЛМ"}
mrca = min((node for node,s in children.items() if s>=hlm_set), key=lambda x: len(children[x]))
row = mrca-N; a1,a2 = int(L[row][0]), int(L[row][1])
def hb(x): return sorted(blocks[i]["b"] for i in children[x] if i in hlm_set)
c1, c2 = hb(a1), hb(a2)
pure_main = (max(c1)<=16 and min(c2)>=17) or (max(c2)<=16 and min(c1)>=17)
print("HLM branch split:", c1[:2],"..",len(c1), "/", c2[:2],"..",len(c2), "pure:", pure_main)

cl6 = fcluster(L, 6, criterion="maxclust")
ari6 = adjusted_rand_score(groups, cl6)
print("Ward k=6 ARI:", round(ari6,3))

# ---- Фиг.1 Дендрограмма ----
labels = [f'{b["code"]}-{b["b"]:02d}' for b in blocks]
fig, ax = plt.subplots(figsize=(11.5, 13.2))
d = dendrogram(L, labels=labels, orientation="right", ax=ax,
               leaf_font_size=7.5, color_threshold=0, above_threshold_color="#555")
for tick, i in zip(ax.get_ymajorticklabels(), d["leaves"]):
    tick.set_color(COLORS[groups[i]])
    tick.set_fontweight("bold" if groups[i].startswith("ХЛМ") else "normal")
ax.set_xlabel("Расстояние (Ward, Burrows' Delta, 1000 самых частотных иероглифов)", fontsize=11)
ax.set_title("Кластеризация Ward: 103 фрагмента пяти романов (блоки по 5 глав)", fontsize=13, pad=12)
handles = [Patch(facecolor=COLORS[g], label=g) for g in GROUP_LABELS]
ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.9)
plt.tight_layout(); fig.savefig(os.path.join(FIGS,"fig1_dendrogram.png"), dpi=180); plt.close(fig)

# ---- Фиг.1b: ветвь ХЛМ крупно ----
fig, ax = plt.subplots(figsize=(8.5, 5.6))
hlm_blocks = [b for b in blocks if b["code"]=="ХЛМ"]
cH = Counter()
for b in hlm_blocks: cH.update(b["freqs"])
mfw_h = [w for w,_ in cH.most_common(MFW_N)]
Zh = zmat(hlm_blocks, mfw_h); Dh = dmat(Zh)
Lh = linkage(squareform(Dh), method="ward")
lab_h = [f'гл. { (b["b"]-1)*5+1 }–{ min(b["b"]*5,120) }' for b in hlm_blocks]
dh = dendrogram(Lh, labels=lab_h, orientation="right", ax=ax, leaf_font_size=9,
                color_threshold=0, above_threshold_color="#555")
for tick, i in zip(ax.get_ymajorticklabels(), dh["leaves"]):
    g = "ХЛМ-A (1–80)" if hlm_blocks[i]["b"]<=16 else "ХЛМ-B (81–120)"
    tick.set_color(COLORS[g]); tick.set_fontweight("bold")
ax.set_xlabel("Расстояние (Ward, Delta)", fontsize=10)
ax.set_title("Ветвь «Сна в красном тереме» крупным планом (24 блока)", fontsize=12.5, pad=10)
handles = [Patch(facecolor=COLORS[g], label=g) for g in GROUP_LABELS[:2]]
ax.legend(handles=handles, loc="lower right", fontsize=9)
plt.tight_layout(); fig.savefig(os.path.join(FIGS,"fig1b_hlm_branch.png"), dpi=180); plt.close(fig)
cl2h = fcluster(Lh, 2, criterion="maxclust")
resh = [(hlm_blocks[i]["b"], cl2h[i]) for i in range(24)]
pure_h = len({c for b,c in resh if b<=16})==1 and len({c for b,c in resh if b>16})==1 and resh[0][1]!=resh[-1][1]
print("HLM-only k=2 pure:", pure_h)

# ---- Валидация LOO (контрольные романы) ----
ctrl_idx = [i for i,b in enumerate(blocks) if b["code"]!="ХЛМ"]
ctrl_codes = sorted({blocks[i]["code"] for i in ctrl_idx})
correct, mis = 0, []
for i in ctrl_idx:
    d_best, best = 1e9, None
    for code in ctrl_codes:
        others = [j for j in ctrl_idx if blocks[j]["code"]==code and j!=i]
        dd = D[i, others].mean()
        if dd < d_best: d_best, best = dd, code
    if best==blocks[i]["code"]: correct+=1
    else: mis.append((labels[i], best))
val_acc = correct/len(ctrl_idx)
print(f"LOO controls: {correct}/{len(ctrl_idx)} = {val_acc:.3f}", mis)

# ---- Атрибуция ХЛМ к центроидам A/B ----
idxA = [i for i,b in enumerate(blocks) if b["code"]=="ХЛМ" and b["b"]<=16]
idxB = [i for i,b in enumerate(blocks) if b["code"]=="ХЛМ" and b["b"]>16]
hlm_correct = sum(((D[i,[j for j in idxA if j!=i]].mean() < D[i,[j for j in idxB if j!=i]].mean())==(i in idxA)) for i in idxA+idxB)
hlm_idx = idxA+idxB
adj = [D[hlm_idx[k], hlm_idx[k+1]] for k in range(len(hlm_idx)-1)]
boundary = D[hlm_idx[15], hlm_idx[16]]
others = [x for k,x in enumerate(adj) if k!=15]
intraA = D[np.ix_(idxA,idxA)][np.triu_indices(16,1)].mean()
intraB = D[np.ix_(idxB,idxB)][np.triu_indices(8,1)].mean()
interAB = D[np.ix_(idxA,idxB)].mean()
print(f"HLM A/B attribution {hlm_correct}/24; boundary ratio {boundary/np.mean(others):.2f}; intraA {intraA:.4f} intraB {intraB:.4f} inter {interAB:.4f}")

# ---- Фиг.2 MDS ----
try:
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42, n_init=4, max_iter=600)
except TypeError:  # scikit-learn >= 1.10
    mds = MDS(n_components=2, metric="precomputed", random_state=42, n_init=4, max_iter=600)
XYm = mds.fit_transform(D)
fig, ax = plt.subplots(figsize=(9.5, 7.2))
for g in GROUP_LABELS:
    pts = XYm[[i for i in range(N) if groups[i]==g]]
    ax.scatter(pts[:,0], pts[:,1], s=46, color=COLORS[g], label=g, edgecolor="white", lw=0.4)
for i in idxA+idxB:
    ax.annotate(str(blocks[i]["b"]), XYm[i], fontsize=6.5, ha="center", va="center", color="white", weight="bold")
ax.set_title("MDS матрицы Burrows' Delta, 1000 MFW (номера = блоки ХЛМ)", fontsize=13)
ax.legend(fontsize=10); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); fig.savefig(os.path.join(FIGS,"fig2_mds.png"), dpi=180); plt.close(fig)

# ---- Фиг.3 Rolling по главам ХЛМ ----
hlm_ch = raw_chapters["ХЛМ"]
ch_counts, ch_totals = [], []
for t in hlm_ch:
    c, tot = hanzi_freqs(t); ch_counts.append(c); ch_totals.append(tot)
Mch = np.array([[c.get(w,0)/tot for w in mfw_h] for c,tot in zip(ch_counts,ch_totals)])
mu, sd = Mch.mean(axis=0), Mch.std(axis=0, ddof=1); sd[sd==0]=1e-12
Zch = (Mch-mu)/sd
# leave-one-out: каждая глава сравнивается с центрами, построенными БЕЗ неё самой
n_ch = Zch.shape[0]
dA = np.zeros(n_ch); dB = np.zeros(n_ch)
for i in range(n_ch):
    mA = np.ones(80, bool); mB = np.ones(n_ch-80, bool)
    if i < 80: mA[i] = False
    else: mB[i-80] = False
    dA[i] = np.abs(Zch[i] - Zch[:80][mA].mean(axis=0)).mean()
    dB[i] = np.abs(Zch[i] - Zch[80:][mB].mean(axis=0)).mean()
fig, ax = plt.subplots(figsize=(11.5, 5.2))
x = np.arange(1,121)
ax.plot(x, dA, color=COLORS["ХЛМ-A (1–80)"], lw=1.8, label="дельта до центра глав 1–80")
ax.plot(x, dB, color=COLORS["ХЛМ-B (81–120)"], lw=1.8, label="дельта до центра глав 81–120")
ax.axvline(80.5, color="#333", ls="--", lw=1.2)
ax.text(81, ax.get_ylim()[1]*0.995, " граница 80/81", fontsize=10, va="top")
ax.set_xlabel("Глава", fontsize=11); ax.set_ylabel("Burrows' Delta", fontsize=11)
ax.set_title("Расстояние каждой главы до двух стилевых центров «Сна в красном тереме»", fontsize=13)
ax.legend(fontsize=10); ax.set_xlim(1,120)
plt.tight_layout(); fig.savefig(os.path.join(FIGS,"fig3_rolling.png"), dpi=180); plt.close(fig)
sign_ok = int((dA[:80]<dB[:80]).sum()), int((dB[80:]<dA[80:]).sum())
exc = [i+1 for i in range(n_ch) if (dA[i] < dB[i]) != (i < 80)]
print("chapters nearer:", sign_ok, "| margins:", round(float((dB[:80]-dA[:80]).mean()),4), round(float((dA[80:]-dB[80:]).mean()),4))
print("chapter exceptions:", exc)

# ---- Устойчивость по MFW ----
stab = []
for n in (100,300,500,1000,2000):
    Zn = zmat(blocks, mfw_list(n)); Dn = dmat(Zn)
    Ln = linkage(squareform(Dn), method="ward")
    ch_ = {i:{i} for i in range(N)}
    for row,(a,b,dist,cnt) in enumerate(Ln): ch_[N+row]=ch_[int(a)]|ch_[int(b)]
    mr = min((node for node,s in ch_.items() if s>=hlm_set), key=lambda x: len(ch_[x]))
    s = ch_[mr]
    if len(s)!=24:
        stab.append({"mfw":n,"pure":False,"note":"ветвь ХЛМ не выделилась"}); print(n,"branch not clean"); continue
    row = mr-N; x1,x2 = int(Ln[row][0]), int(Ln[row][1])
    def hb2(x): return sorted(blocks[i]["b"] for i in ch_[x] if i in hlm_set)
    s1,s2 = hb2(x1),hb2(x2)
    pure = (max(s1)<=16 and min(s2)>=17) or (max(s2)<=16 and min(s1)>=17)
    cut = "80/81" if pure else f"{(max([v for v in s1 if v<=16] or [0]))}"
    stab.append({"mfw":n,"pure":bool(pure)})
    print(n, "pure:", pure, s1[:2],"..",len(s1),"vs",s2[:2],"..",len(s2))

# ---- Фиг.4 иероглифы-маркеры (служебные иероглифы) ----
ZA, ZB = Z[idxA].mean(axis=0), Z[idxB].mean(axis=0)
FUNC = "的了着呢吗么都也就还又在把被让给跟和与而但却且之其此于以所罢咧哩呀啊哪"
cand = [(w, abs(float(ZA[mfw.index(w)]-ZB[mfw.index(w)]))) for w in FUNC if w in mfw]
cand.sort(key=lambda t:-t[1])
markers = [(w, float(ZA[mfw.index(w)]), float(ZB[mfw.index(w)])) for w,_ in cand[:3]]
print("function-char markers:", markers)
from matplotlib.font_manager import FontProperties
CJK = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
for ax,(ch,_,_) in zip(axes, markers):
    per = [blocks[i]["freqs"].get(ch,0)/blocks[i]["total"]*1000 for i in hlm_idx]
    ax.plot(range(1,25), per, color="#2c5f8a", lw=2, marker="o", ms=4)
    ax.axvline(16.5, color="#c0392b", ls="--", lw=1.2)
    ax.set_title(f"иероглиф «{ch}» (на 1000 зн.)", fontsize=11, fontproperties=CJK)
    ax.set_xlabel("Блок (5 глав)", fontsize=9)
fig.suptitle("Высокочастотные служебные иероглифы: перелом на границе 80-й главы", fontsize=12.5)
plt.tight_layout(); fig.savefig(os.path.join(FIGS,"fig4_markers.png"), dpi=180); plt.close(fig)

summary = {
 "mfw": MFW_N, "blocks_total": N,
 "blocks_per_novel": {c: sum(1 for b in blocks if b["code"]==c) for _,_,c,_ in NOVELS},
 "hlm_branch_pure_split": bool(pure_main), "hlm_only_k2_pure": bool(pure_h),
 "ward_ari_k6": round(float(ari6),3),
 "validation_loo": f"{correct}/{len(ctrl_idx)} ({val_acc*100:.1f}%)", "mis": mis,
 "hlm_ab_attribution": f"{hlm_correct}/24",
 "boundary_ratio": round(float(boundary/np.mean(others)),2),
 "intraA": round(float(intraA),4), "intraB": round(float(intraB),4), "interAB": round(float(interAB),4),
 "chapters_nearer": list(sign_ok), "chapters_exceptions": exc,
 "mfw_stability": stab, "markers": markers,
 "block_sizes": {c: int(np.mean([b["total"] for b in blocks if b["code"]==c])) for _,_,c,_ in NOVELS},
}
with open(os.path.join(BASE,"summary.json"),"w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2)
print("done")
