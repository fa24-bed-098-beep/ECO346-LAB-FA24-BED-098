# D2: 5 vs 7 Fisher-Jenks classes. Run from repo root AFTER submitting predictions: python code/d2.py
exec(open("code/a4.py").read())
fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
for ax, k in zip(axs, [5, 7]):
    c = mc.FisherJenks(d.share.values, k=k)
    cl = m.dist_code.map(dict(zip(d.dist_code, c.yb)))
    col = plt.get_cmap("YlGnBu")(np.linspace(.15, .95, k))
    m[cl.isna()].plot(ax=ax, color="lightgrey", edgecolor="white", lw=.3)
    m[cl.notna()].plot(ax=ax, color=[col[int(i)] for i in cl.dropna()], edgecolor="white", lw=.3)
    small = m[m.n_hh < 50].geometry.representative_point()
    ax.scatter(small.x, small.y, s=14, c="red", lw=0, zorder=3)
    edges = np.r_[0, c.bins]
    h = [Patch(color=col[i], label=f"{edges[i]:.1f} to {edges[i+1]:.1f}") for i in range(k)]
    h += [Patch(color="lightgrey", label="Not surveyed"),
          Line2D([], [], marker="o", ls="", color="red", label="Fewer than 50 households")]
    ax.legend(handles=h, title="% of households", loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, fontsize=7)
    ax.set_title(f"Fisher-Jenks, {k} classes"); ax.axis("off")
    print(f"D2 k={k} breaks:", np.round(c.bins, 2), "| focus class:", int(c.yb[list(d.dist_code).index(FC)]) + 1)
fig.suptitle("Households receiving foreign remittances by district (survey-weighted %). PSLM 2019-20. UTM 42N (EPSG:32642)", fontsize=10)
save("d2_five_vs_seven_classes")
