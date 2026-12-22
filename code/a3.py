# ECO346 Assignment 3. Run from the repository root: python code/a3.py
import io, os, requests
import numpy as np, pandas as pd, geopandas as gpd, matplotlib.pyplot as plt
from matplotlib.colors import Normalize

B = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
R = B + "external/wb_remittances_raw/"
N = 98                                   # >>> last three digits of your reg. number
K = ((N - 1) % 217) + 1                  # focus-country row number
os.makedirs("figures", exist_ok=True)
def save(name): plt.savefig(f"figures/{name}.svg", bbox_inches="tight"); plt.close()

# ================= Question 1 =================
# 1.1 Read raw file (4 note lines above the header), reshape, drop aggregates
raw = pd.read_csv(R + "API_BX.TRF.PWKR.DT.GD.ZS_DS2_en_csv_v2_11345.csv", skiprows=4)
meta = pd.read_csv(R + "Metadata_Country_API_BX.TRF.PWKR.DT.GD.ZS_DS2_en_csv_v2_11345.csv")
years = [c for c in raw.columns if c.isdigit()]
long = raw.melt(id_vars=["Country Name", "Country Code"], value_vars=years,
                var_name="year", value_name="remit")
long["year"] = long["year"].astype(int)
j = long.merge(meta[["Country Code", "Region"]], on="Country Code", how="left", indicator=True)
print("1.1 join check:", j.drop_duplicates("Country Code")["_merge"].value_counts().to_dict())
econ = j[j.Region.notna()]                               # aggregates have no Region
print("1.1 economies:", econ["Country Code"].nunique(),
      "| with a 2023 value:", econ[(econ.year == 2023) & econ.remit.notna()]["Country Code"].nunique())

# 1.2 Join 2023 to the map on three keys
g = gpd.read_file(io.BytesIO(requests.get(B + "geo/world_ne110.gpkg").content))
print("map units:", len(g), g.crs)
v23 = econ[econ.year == 2023][["Country Code", "remit"]].rename(columns={"remit": "r2023"})
for key in ["ISO_A3", "ISO_A3_EH", "ADM0_A3"]:
    m = g.merge(v23, left_on=key, right_on="Country Code", how="left")
    print(f"1.2 key {key}: {m.r2023.notna().sum()} of {len(g)} map units get a value")

# 1.3 Best key + anti-joins + recode
KEY = "ISO_A3_EH"
m = g.merge(v23, left_on=KEY, right_on="Country Code", how="left")
print("1.3 map units WITHOUT a value:\n", m[m.r2023.isna()][["ADMIN", KEY]].to_string())
d_ok = v23[v23.r2023.notna()]
print("1.3 countries with a value NOT on the map:\n", d_ok[~d_ok["Country Code"].isin(g[KEY])].to_string())
g.loc[g.ADMIN == "Kosovo", KEY] = "XKX"                    # WB code for Kosovo
m = g.merge(v23, left_on=KEY, right_on="Country Code", how="left")
print("1.3 FINAL map units with a value:", m.r2023.notna().sum())

# 1.4 Focus country
fc = pd.read_csv(B + "countries.csv").iloc[K - 1]
code = fc["iso3"]
val = v23.loc[v23["Country Code"] == code, "r2023"]
print(f"1.4 focus: k={K}, {fc['country']} ({code}); 2023 value:",
      None if val.empty or val.isna().all() else round(val.iloc[0], 2),
      "| has map unit:", code in set(g[KEY]))

# 1.5 Equal Earth map (no Antarctica), sequential palette
EE, WM = "EPSG:8857", "EPSG:3857"
m = m[m.ADMIN != "Antarctica"]
def remit_map(ax, crs, title):
    m.to_crs(crs).plot(column="r2023", ax=ax, cmap="YlGnBu", scheme="quantiles", k=6,
        edgecolor="white", linewidth=.2, legend=True,
        legend_kwds={"title": "% of GDP", "loc": "lower left", "fmt": "{:.1f}", "fontsize": 8},
        missing_kwds={"color": "lightgrey", "label": "No data"})
    ax.set_title(title, fontsize=10); ax.axis("off")
cap = "Personal remittances received, 2023 (% of GDP)"
fig, ax = plt.subplots(figsize=(12, 6.5))
remit_map(ax, EE, f"{cap}. Source: World Bank WDI. Projection: Equal Earth (EPSG:8857). Grey = no data")
save("fig1_equal_earth")

# ================= Question 2 =================
w = g[g.ADMIN != "Antarctica"]
tab = pd.DataFrame({
    "Web Mercator %": w.to_crs(WM).area.groupby(w.CONTINENT).sum(),
    "Equal Earth %": w.to_crs(EE).area.groupby(w.CONTINENT).sum()})
tab = (100 * tab / tab.sum()).round(1)
print("2.1 area shares by continent:\n", tab.to_string())

fig, axs = plt.subplots(2, 1, figsize=(11, 12))
remit_map(axs[0], WM, f"{cap}. World Bank WDI. Web Mercator (EPSG:3857)")
remit_map(axs[1], EE, f"{cap}. World Bank WDI. Equal Earth (EPSG:8857)")
save("fig2_mercator_vs_equal_earth")

# ================= Question 3 =================
c = econ.pivot(index="Country Code", columns="year", values="remit")[[2013, 2023]].dropna()
c["chg"] = c[2023] - c[2013]
mc = m.merge(c[["chg"]], left_on=KEY, right_index=True, how="left")
on_map = mc.dropna(subset=["chg"])
print("3.1 with both years (data):", len(c), "| on the map:", len(on_map))
print("3.1 falls on the map:", (on_map.chg < 0).sum())
top, bot = on_map.loc[on_map.chg.idxmax()], on_map.loc[on_map.chg.idxmin()]
print(f"3.1 largest rise: {top.ADMIN} {top.chg:.2f} | largest fall: {bot.ADMIN} {bot.chg:.2f}")
f = c.chg.get(code)
print("3.1 focus change:", "no change can be computed" if f is None or np.isnan(f) else round(f, 2))

LIM = 10                                                   # same length on both sides of 0
fig, ax = plt.subplots(figsize=(12, 6.5))
mc.to_crs(EE).plot(column="chg", ax=ax, cmap="RdBu_r", norm=Normalize(-LIM, LIM),
    edgecolor="white", linewidth=.2, legend=True,
    legend_kwds={"label": "Change, percentage points of GDP (capped at ±10)", "shrink": .6},
    missing_kwds={"color": "lightgrey", "label": "No data"})
ax.set_title("Change in remittances received, 2013 to 2023 (pp of GDP). World Bank WDI. "
             "Equal Earth (EPSG:8857). Grey = no data", fontsize=10); ax.axis("off")
save("fig3_change")
