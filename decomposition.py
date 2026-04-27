"""
Decompose the first-to-last change in the lifetime wellbeing index into:
  contrib_L = (L2 - L1) * W2   — life-expectancy contribution
  contrib_W = (W2 - W1) * L1   — happiness contribution
  sum       = L2*W2 - L1*W1    (exact)

Charts:
  1. Scatter: contrib_W vs contrib_L, all countries, colored by region
  2. Histogram: LE share among countries where LW rose, with pooled/cross-section
     regression-based decomposition shown as reference lines
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FixedLocator
from scipy import stats
from pathlib import Path

DATA_ROOT = Path("../Total Lifetime Wellbeing")
OUTPUT    = Path("output")
OUTPUT.mkdir(exist_ok=True)

PERIODS = [2012, 2015, 2018, 2021, 2024]

# ---------------------------------------------------------------------------
# Build panel (same as lifetime_wellbeing.py)
# ---------------------------------------------------------------------------

gdp = pd.read_csv(DATA_ROOT / "gdp-per-capita-worldbank (1)/gdp-per-capita-worldbank.csv")
hap = pd.read_csv(DATA_ROOT / "happiness-cantril-ladder (1)/happiness-cantril-ladder.csv")
le  = pd.read_csv(DATA_ROOT / "life-expectancy (1)/life-expectancy.csv")
gdp = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
hap = hap.rename(columns={"Self-reported life satisfaction": "cantril"})
le  = le.rename(columns={"Life expectancy": "life_exp"})
for df in [gdp, hap, le]:
    mask = df["Code"].notna() & ~df["Code"].fillna("").str.startswith("OWID")
    df.drop(df[~mask].index, inplace=True)

records = []
for p in PERIODS:
    window = [p - 2, p - 1, p]
    hap_p = hap[hap["Year"] == p][["Entity", "Code", "cantril"]].copy()
    gdp_w = gdp[gdp["Year"].isin(window)].groupby(["Entity", "Code"])["gdp"].apply(
        lambda x: np.exp(np.log(x[x > 0]).mean()) if (x > 0).any() else np.nan
    ).reset_index().rename(columns={"gdp": "gdp_mean"})
    le_w = le[le["Year"].isin(window)].groupby(["Entity", "Code"])["life_exp"].mean().reset_index()
    region_map = gdp[gdp["Year"] == p][["Code", "region"]].drop_duplicates("Code")
    merged = (hap_p.merge(gdp_w, on=["Entity","Code"], how="inner")
                   .merge(le_w,  on=["Entity","Code"], how="inner")
                   .merge(region_map, on="Code", how="left"))
    merged["period"] = p
    records.append(merged)

df = pd.concat(records, ignore_index=True)
df = df.dropna(subset=["cantril", "gdp_mean", "life_exp"])
df["log_gdp"] = np.log(df["gdp_mean"])
df["lw"]      = df["cantril"] * df["life_exp"]

# ---------------------------------------------------------------------------
# Build first-to-last decomposition
# ---------------------------------------------------------------------------

rows = []
for (entity, code), grp in df.groupby(["Entity", "Code"]):
    grp = grp.sort_values("period")
    if len(grp) < 2:
        continue
    r1, r2   = grp.iloc[0], grp.iloc[-1]
    W1, W2   = r1["cantril"],  r2["cantril"]
    L1, L2   = r1["life_exp"], r2["life_exp"]
    dlw      = L2*W2 - L1*W1
    contrib_L = (L2 - L1) * W2
    contrib_W = (W2 - W1) * L1
    rows.append({
        "entity":    entity,
        "region":    r1["region"],
        "dlog_gdp":  r2["log_gdp"] - r1["log_gdp"],
        "dL": L2 - L1, "dW": W2 - W1,
        "L1": L1, "W1": W1, "L2": L2, "W2": W2,
        "dlw":       dlw,
        "contrib_L": contrib_L,
        "contrib_W": contrib_W,
        "share_L":   contrib_L / dlw if dlw != 0 else np.nan,
    })

dc = pd.DataFrame(rows)
pos = dc[dc["dlw"] > 0].copy()   # 95 countries where LW rose

# Summary stats
print(f"All countries: {len(dc)}")
print(f"LW rose:  {len(pos)}  |  LW fell: {len(dc[dc['dlw']<0])}")
print()
print("Among countries where LW rose:")
print(f"  Median LE share:   {pos['share_L'].median()*100:.1f}%")
print(f"  Median W share:    {(1-pos['share_L']).median()*100:.1f}%")
clean = pos[pos["share_L"].between(0, 1)]
print(f"  Excluding {len(pos)-len(clean)} where one component went negative:")
print(f"    Median LE share: {clean['share_L'].median()*100:.1f}%")
print(f"    Median W share:  {(1-clean['share_L']).median()*100:.1f}%")

# ---------------------------------------------------------------------------
# Also compute regression-based decomposition of the pooled OLS slope
# For the pooled cross-section: slope_LW = mean_L * slope_W + mean_W * slope_L
# ---------------------------------------------------------------------------

mean_L = df["life_exp"].mean()
mean_W = df["cantril"].mean()
s_W, _, r_W, _, _ = stats.linregress(df["log_gdp"], df["cantril"])
s_L, _, r_L, _, _ = stats.linregress(df["log_gdp"], df["life_exp"])
s_LW, _, r_LW, _, _ = stats.linregress(df["log_gdp"], df["lw"])

approx_slope  = mean_L * s_W + mean_W * s_L
contrib_W_reg = mean_L * s_W
contrib_L_reg = mean_W * s_L

print()
print("Pooled cross-sectional regression decomposition:")
print(f"  Actual LW slope:          {s_LW:.2f}")
print(f"  Approx (mean_L*β_W + mean_W*β_L): {approx_slope:.2f}")
print(f"  W contribution (mean_L * β_W):    {contrib_W_reg:.2f}  ({contrib_W_reg/approx_slope*100:.1f}%)")
print(f"  L contribution (mean_W * β_L):    {contrib_L_reg:.2f}  ({contrib_L_reg/approx_slope*100:.1f}%)")

# ---------------------------------------------------------------------------
# Region colours
# ---------------------------------------------------------------------------

REGION_COLORS = {
    "Africa":        "#e08214",
    "Asia":          "#2c7bb6",
    "Europe":        "#1a9641",
    "North America": "#d7191c",
    "South America": "#7b3294",
    "Oceania":       "#636363",
}
DEFAULT_COLOR = "#aaaaaa"

def rc(r):
    for key in REGION_COLORS:
        if isinstance(r, str) and key in r:
            return REGION_COLORS[key]
    return DEFAULT_COLOR

dc["color"] = dc["region"].apply(rc)
USA_COLOR, USA_EC = "#FFD700", "black"

# ---------------------------------------------------------------------------
# Chart 1: Scatter — contrib_W (x) vs contrib_L (y), colored by region
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

other = dc[dc["entity"] != "United States"]
usa   = dc[dc["entity"] == "United States"].iloc[0]

ax.scatter(other["contrib_W"], other["contrib_L"],
           c=other["color"], s=22, alpha=0.72, linewidths=0.3, edgecolors="white")

ax.scatter(usa["contrib_W"], usa["contrib_L"],
           color=USA_COLOR, s=90, zorder=10, edgecolors=USA_EC, linewidths=0.8,
           label="United States")
ax.annotate("United States", xy=(usa["contrib_W"], usa["contrib_L"]),
            xytext=(6, 4), textcoords="offset points", fontsize=9, fontweight="bold")

# Reference lines
lim = max(abs(dc["contrib_W"].quantile(0.02)), abs(dc["contrib_W"].quantile(0.98)),
          abs(dc["contrib_L"].quantile(0.02)), abs(dc["contrib_L"].quantile(0.98))) * 1.1
ax.axhline(0, color="gray", lw=0.9, ls="--", alpha=0.6)
ax.axvline(0, color="gray", lw=0.9, ls="--", alpha=0.6)
# Equal-contribution line (y = x)
diag = np.linspace(-lim, lim, 200)
ax.plot(diag, diag, color="black", lw=1.2, ls=":", alpha=0.5, label="Equal contributions (y = x)")

ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.grid(axis="both", ls="--", alpha=0.3)

patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles=handles + patches, fontsize=8, framealpha=0.9, loc="upper left", ncol=2)

ax.set_xlabel("Happiness (W) contribution to ΔLW  =  (W₂ − W₁) × L₁", fontsize=12)
ax.set_ylabel("Life expectancy (L) contribution to ΔLW  =  (L₂ − L₁) × W₂", fontsize=12)
ax.set_title(
    "Decomposition of lifetime wellbeing index change, 2012–2024\n"
    "Each point is a country (first to last period observation). Points above the dotted line = LE contributed more than happiness.",
    fontsize=13, fontweight="bold"
)
plt.tight_layout()
fig.savefig(OUTPUT / "05_decomposition_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: 05_decomposition_scatter.png")

# ---------------------------------------------------------------------------
# Chart 2: Histogram of LE share, countries where LW rose
# ---------------------------------------------------------------------------
from scipy.stats import gaussian_kde

shares = pos["share_L"].values
# Winsorize for display at 2.5/97.5
p025, p975 = np.percentile(shares, 2.5), np.percentile(shares, 97.5)
shares_w = np.clip(shares, p025, p975)

# Stacked by region (so ordering matters)
region_order = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]
BIN_WIDTH = 0.05
bins = np.arange(np.floor(p025/BIN_WIDTH)*BIN_WIDTH,
                 np.ceil(p975/BIN_WIDTH)*BIN_WIDTH + BIN_WIDTH, BIN_WIDTH)

fig, ax = plt.subplots(figsize=(11, 6))
bottom = np.zeros(len(bins) - 1)
for region in region_order:
    sub = pos[pos["region"].apply(lambda r: isinstance(r, str) and region in r)]
    if sub.empty:
        continue
    vals = np.clip(sub["share_L"].values, p025, p975)
    counts, _ = np.histogram(vals, bins=bins)
    color = REGION_COLORS.get(region, DEFAULT_COLOR)
    ax.bar(bins[:-1], counts, width=BIN_WIDTH, align="edge",
           bottom=bottom, color=color, alpha=0.78,
           label=f"{region} (n={len(sub)})", edgecolor="white", linewidth=0.4)
    bottom += counts

# KDE overlay scaled to count axis
kde = gaussian_kde(shares_w, bw_method="silverman")
x_kde = np.linspace(bins[0], bins[-1], 500)
y_kde = kde(x_kde) * len(pos) * BIN_WIDTH
ax2 = ax.twinx()
ax2.plot(x_kde, y_kde, color="#333333", lw=2.2)
ax2.fill_between(x_kde, y_kde, alpha=0.07, color="#333333")
ax2.set_ylim(0, ax2.get_ylim()[1])
ax2.set_yticks([])

# Reference lines
ax.axvline(0.5, color="black", lw=1.2, ls=":", alpha=0.6, label="Equal contributions (50%)")
ax.axvline(pos["share_L"].median(), color="#555555", lw=1.5, ls="--",
           label=f"Median LE share = {pos['share_L'].median()*100:.0f}%")

# Cross-section decomposition reference
ax.axvline(contrib_L_reg / approx_slope, color="#888888", lw=1.2, ls="-.",
           label=f"Cross-section LE share = {contrib_L_reg/approx_slope*100:.0f}%")

ax.set_xlabel("Share of ΔLW attributable to ΔL  =  (L₂−L₁)·W₂ / ΔLW", fontsize=12)
ax.set_ylabel("Number of countries", fontsize=12)
ax.set_title(
    f"Life expectancy vs happiness contributions to lifetime wellbeing change\n"
    f"{len(pos)} countries where LW index rose (2012→2024)  |  Winsorized at 2.5th/97.5th percentiles",
    fontsize=13, fontweight="bold"
)
ax.set_xlim(bins[0], bins[-1])
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%"))

handles1, labels1 = ax.get_legend_handles_labels()
patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()
           if any(isinstance(r2, str) and r in r2 for r2 in pos["region"])]
ax.legend(handles=handles1 + patches, fontsize=8.5, framealpha=0.9, loc="upper right", ncol=2)
ax.grid(axis="y", ls="--", alpha=0.4)
plt.tight_layout()
fig.savefig(OUTPUT / "06_decomposition_shares.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 06_decomposition_shares.png")
