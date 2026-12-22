# W2: Robinson vs Equal Earth. Run from repo root AFTER submitting predictions: python code/w2.py
exec(open("code/a3.py").read())
ROB = "ESRI:54030"
fig, axs = plt.subplots(2, 1, figsize=(11, 12))
remit_map(axs[0], ROB, f"{cap}. World Bank WDI. Robinson (ESRI:54030). Grey = no data")
remit_map(axs[1], EE, f"{cap}. World Bank WDI. Equal Earth (EPSG:8857). Grey = no data")
save("w2_robinson_vs_equal_earth")
rob = w.to_crs(ROB).area.groupby(w.CONTINENT).sum()
print("W2 Robinson area shares %:\n", (100 * rob / rob.sum()).round(1).to_string())
foc = g[g[KEY] == code]
if foc.empty: foc = g[g.ADMIN == "Pakistan"]
print("W2 area ratio Robinson / Equal Earth:", round(foc.to_crs(ROB).area.sum() / foc.to_crs(EE).area.sum(), 2))
