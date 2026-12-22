# ECO346 Assignment 4. Run from the repository root: python code/a4.py
import io, os, requests
import numpy as np, pandas as pd, geopandas as gpd, mapclassify as mc
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

B = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
N = 98                                      # >>> last three digits of your reg. number
os.makedirs("figures", exist_ok=True)
CRS = "EPSG:32642"                          # UTM zone 42N (projection named on the maps)
def save(name): plt.savefig(f"figures/{name}.svg", bbox_inches="tight"); plt.close()

hh = pd.read_csv(B + "pslm_hh_subset.csv", usecols=["hhid", "prov_code", "dist_code", "hhweight", "hh_inc_remit_for"])
codes = pd.read_csv(B + "geo/pslm2019_district_codes.csv")
g = gpd.read_file(io.BytesIO(requests.get(B + "geo/pak_districts_pslm2019.gpkg").content))

K = ((N - 1) % 126) + 1
focus = codes.iloc[K - 1]; FC = int(focus.dist_code)
print(f"focus: k={K}, {focus.pslm_name} (dist_code {FC})")

# ================= Question 1 =================
hh["recv"] = (hh.hh_inc_remit_for > 0).astype(float)
ok = hh.dropna(subset=["hh_inc_remit_for"])              # missing values left out of every share
def wshare(x): return 100 * np.average(x.recv, weights=x.hhweight)
d = pd.DataFrame({"share": ok.groupby("dist_code").apply(wshare, include_groups=False),
                  "n_valid": ok.groupby("dist_code").size()})
d["n_hh"] = hh.groupby("dist_code").size()                # households in the file
d = d.reset_index()
m = g.merge(d, on="dist_code", how="left")
print("1.2 map units with a value:", m.share.notna().sum(), "of", len(m))
print("1.2 districts with < 50 households:", (d.n_hh < 50).sum())
print("1.2 districts with share exactly 0:", (d.share == 0).sum())

# ================= Question 2 =================
q5 = mc.Quantiles(d.share.values, k=5)
print("2.1 quantile break values (upper bounds):", np.round(q5.bins, 2))
print("2.1 districts per quantile class:", np.bincount(q5.yb, minlength=5).tolist(),
      "| zero-share districts:", (d.share == 0).sum())

pos = d.share[d.share > 0].values                          # own design: zero = its own class
own_bins = np.r_[0, mc.Quantiles(pos, k=4).bins]
print("2.2 own classification upper bounds:", np.round(own_bins, 2))
fj = mc.FisherJenks(d.share.values, k=5)
print("2.2 Fisher-Jenks upper bounds:", np.round(fj.bins, 2))
d["own"] = np.where(d.share == 0, 0, np.digitize(d.share, own_bins[1:-1], right=True) + 1)
d["fj"] = fj.yb
m = g.merge(d, on="dist_code", how="left").to_crs(CRS)

pal = plt.get_cmap("YlGnBu")(np.linspace(.15, .95, 5))
def class_map(ax, col, labels, title):
    ns = m[m[col].isna()]; sv = m[m[col].notna()]
    ns.plot(ax=ax, color="lightgrey", edgecolor="white", lw=.3)
    sv.plot(ax=ax, color=[pal[int(c)] for c in sv[col]], edgecolor="white", lw=.3)
    small = sv[sv.n_hh < 50].geometry.representative_point()
    ax.scatter(small.x, small.y, s=14, c="red", marker="o", lw=0, zorder=3)
    ax.set_title(title, fontsize=9); ax.axis("off")
    h = [Patch(color=pal[i], label=labels[i]) for i in range(5)]
    h += [Patch(color="lightgrey", label="Not surveyed"),
          Line2D([], [], marker="o", ls="", color="red", label="Fewer than 50 households")]
    ax.legend(handles=h, title="% of households", loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, fontsize=7, title_fontsize=8)
f = lambda a, b: f"{a:.1f} to {b:.1f}"
own_lab = ["0 (exactly zero)", f"above 0 to {own_bins[1]:.1f}"] + [f(own_bins[i], own_bins[i + 1]) for i in range(1, 4)]
fj_edges = np.r_[0, fj.bins]
fj_lab = [f(fj_edges[i], fj_edges[i + 1]) for i in range(5)]
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
class_map(axs[0], "own", own_lab, "Own classes: zero + quartiles of positive shares")
class_map(axs[1], "fj", fj_lab, "Fisher-Jenks, 5 classes")
fig.suptitle("Households receiving foreign remittances by district, PSLM 2019-20 (survey-weighted %). "
             "Source: PSLM 2019-20. Projection: UTM 42N (EPSG:32642)", fontsize=10)
save("fig2_classification_maps")

# ================= Question 3 =================
pv = ok.groupby("prov_code").apply(wshare, include_groups=False)
pname = {1: "Khyber Pakhtunkhwa", 2: "Punjab (incl. Islamabad)", 3: "Sindh", 4: "Balochistan"}
print("3.1 provincial shares:", {pname[k]: round(v, 1) for k, v in pv.items()})
dd = d.merge(hh.drop_duplicates("dist_code")[["dist_code", "prov_code"]], on="dist_code")
dd["gap"] = dd.share - dd.prov_code.map(pv)
dd = dd.merge(codes[["dist_code", "pslm_name"]], on="dist_code")
print("3.3 biggest gaps from province average:\n",
      dd.reindex(dd.gap.abs().sort_values(ascending=False).index).head(6)
      [["pslm_name", "prov_code", "share", "gap", "n_hh"]].round(1).to_string())
print("3.3 zero-share districts by province:", dd[dd.share == 0].groupby("prov_code").size().to_dict())

m["prov_share"] = m.pslm_prov.map(pv)
vmax = np.ceil(d.share.max())
norm = mpl.colors.Normalize(0, vmax); cm = "YlGnBu"
fig, axs = plt.subplots(1, 2, figsize=(14, 7))
for ax, col, ttl in [(axs[0], "prov_share", "Provinces"), (axs[1], "share", "Districts")]:
    m[m[col].isna()].plot(ax=ax, color="lightgrey", edgecolor="white", lw=.3)
    m[m[col].notna()].plot(column=col, ax=ax, cmap=cm, norm=norm, edgecolor="white", lw=.3)
    ax.set_title(ttl); ax.axis("off")
axs[0].legend(handles=[Patch(color="lightgrey", label="Not surveyed")], loc="lower left", fontsize=8)
fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cm), ax=axs, shrink=.6, label="% of households receiving foreign remittances")
fig.suptitle("Foreign remittances, provinces vs districts, PSLM 2019-20 (survey-weighted %). "
             "Source: PSLM 2019-20. Projection: UTM 42N (EPSG:32642)", fontsize=10)
save("fig3_province_vs_district")

# ================= Question 4 =================
r = d[d.dist_code == FC].iloc[0]
print(f"4.1 focus {focus.pslm_name}: share={r.share:.2f}, households={int(r.n_hh)}, Fisher-Jenks class={int(r.fj) + 1}")
print("4.1 recipients in the sample (unweighted):", int(ok[ok.dist_code == FC].recv.sum()), "of", int(r.n_valid))

# ================= Question 5 (redesign: shares with uncertainty) =================
def wilson(p, neff, z=1.96):
    p = p / 100; den = 1 + z**2 / neff
    c = (p + z**2 / (2 * neff)) / den; h = z * np.sqrt(p * (1 - p) / neff + z**2 / (4 * neff**2)) / den
    return 100 * (c - h), 100 * (c + h)
ne = ok.groupby("dist_code").hhweight.apply(lambda w: w.sum()**2 / (w**2).sum()).rename("neff")
u = d.merge(ne, on="dist_code")
u[["lo", "hi"]] = [wilson(p, n) for p, n in zip(u.share, u.neff)]
u = u.sort_values("share").reset_index(drop=True)
cols = np.where(u.dist_code == FC, "crimson", np.where(u.n_hh < 50, "darkorange", "steelblue"))
fig, ax = plt.subplots(figsize=(9, 14))
ax.hlines(u.index, u.lo, u.hi, color=cols, lw=1.4)
ax.scatter(u.share, u.index, c=cols, s=14, zorder=3)
ax.set_yticks([]); ax.set_xlabel("% of households receiving foreign remittances (95% interval)")
ax.set_ylabel("126 surveyed districts, sorted by share")
ax.legend(handles=[Line2D([], [], color="steelblue", marker="o", label="District"),
                   Line2D([], [], color="darkorange", marker="o", label="Fewer than 50 households"),
                   Line2D([], [], color="crimson", marker="o", label=f"Focus: {focus.pslm_name}")], loc="lower right")
ax.set_title("District shares with 95% Wilson intervals (effective sample size), PSLM 2019-20", fontsize=10)
save("fig5_redesign_intervals")
fr = u[u.dist_code == FC].iloc[0]
print(f"5 focus interval: {fr.lo:.1f} to {fr.hi:.1f}; widest interval: {(u.hi - u.lo).max():.1f} pp")
