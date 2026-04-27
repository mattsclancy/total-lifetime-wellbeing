"""
Total lifetime wellbeing using HALE (healthy life expectancy) instead of
total life expectancy. HALE data ends at 2021, so only 4 periods are used
(2012, 2015, 2018, 2021) vs 5 in the total-LE version.

Charts produced (parallel to lifetime_wellbeing.py):
  1. Pooled scatter: lifetime HALE wellbeing index vs mean log GDP
  2. Within-country trendlines colored by slope
  3. KDE of within-country slopes — Cantril alone (4-period panel)
  4. KDE of within-country slopes — lifetime HALE wellbeing index
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FixedLocator
from scipy import stats
from scipy.stats import gaussian_kde
from pathlib import Path

DATA_ROOT = Path("../Total Lifetime Wellbeing")
OUTPUT    = Path("output")
OUTPUT.mkdir(exist_ok=True)

PERIODS   = [2012, 2015, 2018, 2021]   # 2024 excluded: HALE ends at 2021
MIN_PERIODS = 3

# ---------------------------------------------------------------------------
# Load raw data
# ---------------------------------------------------------------------------

gdp  = pd.read_csv(DATA_ROOT / "gdp-per-capita-worldbank (1)/gdp-per-capita-worldbank.csv")
hap  = pd.read_csv(DATA_ROOT / "happiness-cantril-ladder (1)/happiness-cantril-ladder.csv")
hale = pd.read_csv(DATA_ROOT / "healthy-life-expectancy-at-birth/healthy-life-expectancy-at-birth.csv")

gdp  = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
hap  = hap.rename(columns={"Self-reported life satisfaction": "cantril"})
hale = hale.rename(columns={hale.columns[3]: "hale"})

for df in [gdp, hap, hale]:
    mask = df["Code"].notna() & ~df["Code"].fillna("").str.startswith("OWID")
    df.drop(df[~mask].index, inplace=True)

# ---------------------------------------------------------------------------
# Build period panel
# ---------------------------------------------------------------------------

records = []
for p in PERIODS:
    window = [p - 2, p - 1, p]

    hap_p = hap[hap["Year"] == p][["Entity", "Code", "cantril"]].copy()

    gdp_w = gdp[gdp["Year"].isin(window)].groupby(["Entity", "Code"])["gdp"].apply(
        lambda x: np.exp(np.log(x[x > 0]).mean()) if (x > 0).any() else np.nan
    ).reset_index().rename(columns={"gdp": "gdp_mean"})

    hale_w = hale[hale["Year"].isin(window)].groupby(["Entity", "Code"])["hale"].mean().reset_index()

    region_map = gdp[gdp["Year"] == p][["Code", "region"]].drop_duplicates("Code")

    merged = (
        hap_p
        .merge(gdp_w,      on=["Entity", "Code"], how="inner")
        .merge(hale_w,     on=["Entity", "Code"], how="inner")
        .merge(region_map, on="Code",              how="left")
    )
    merged["period"] = p
    records.append(merged)

df = pd.concat(records, ignore_index=True)
df = df.dropna(subset=["cantril", "gdp_mean", "hale"])
df = df[df["gdp_mean"] > 0]

df["log_gdp"]      = np.log(df["gdp_mean"])
df["lifetime_hale"] = df["cantril"] * df["hale"]

print(f"Total country-period observations: {len(df)}")
print(f"Countries: {df['Entity'].nunique()}")
print(f"Observations per period:\n{df.groupby('period').size()}")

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

def region_color(r):
    for key in REGION_COLORS:
        if isinstance(r, str) and key in r:
            return REGION_COLORS[key]
    return DEFAULT_COLOR

df["color"] = df["region"].apply(region_color)

USA       = "United States"
USA_COLOR = "#FFD700"
USA_EC    = "black"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_ols_line(ax, x, y, color="black", lw=2.2):
    mask = np.isfinite(x) & np.isfinite(y)
    slope, intercept, r, _, _ = stats.linregress(x[mask], y[mask])
    xr = np.linspace(x[mask].min(), x[mask].max(), 200)
    ax.plot(xr, intercept + slope * xr, color=color, lw=lw, ls="--",
            label=f"OLS  β={slope:.1f},  R²={r**2:.2f}")
    return slope, intercept, r**2


def legend_patches(ax, loc="lower right"):
    patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
    ax.legend(handles=patches, fontsize=8, framealpha=0.9, loc=loc)


def dollar_xticks(ax):
    ticks = ax.get_xticks()
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"${np.exp(t):,.0f}" for t in ticks], fontsize=9)


# ---------------------------------------------------------------------------
# Chart 1: Pooled scatter
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))
ax.scatter(df["log_gdp"], df["lifetime_hale"],
           c=df["color"], s=16, alpha=0.55, linewidths=0.3, edgecolors="white",
           rasterized=True)
slope_p, intercept_p, r2_p = add_ols_line(ax, df["log_gdp"].values, df["lifetime_hale"].values)
legend_patches(ax)
dollar_xticks(ax)
ax.grid(axis="both", ls="--", alpha=0.35)
ax.set_xlabel("GDP per capita (2021 int'l $, PPP, log scale — 3-yr geometric mean)", fontsize=12)
ax.set_ylabel("Lifetime HALE wellbeing index\n(Cantril score × healthy life expectancy at birth)", fontsize=12)
ax.set_title(
    "Lifetime HALE wellbeing index vs GDP per capita\n"
    f"Pooled OLS across {df['Entity'].nunique()} countries, 4 periods (2012–2021)",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=8, framealpha=0.9, loc="lower right")
plt.tight_layout()
fig.savefig(OUTPUT / "01h_lifetime_hale_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01h_lifetime_hale_scatter.png")

# ---------------------------------------------------------------------------
# Build within-country slopes (HALE index and Cantril)
# ---------------------------------------------------------------------------

cs_hale = []
cs_hap  = []

for (entity, code), grp in df.groupby(["Entity", "Code"]):
    if len(grp) < MIN_PERIODS:
        continue
    s_h, b_h, r_h, _, _ = stats.linregress(grp["log_gdp"], grp["lifetime_hale"])
    s_c, b_c, r_c, _, _ = stats.linregress(grp["log_gdp"], grp["cantril"])
    base = {"entity": entity, "code": code, "n": len(grp),
            "log_gdp_min": grp["log_gdp"].min(), "log_gdp_max": grp["log_gdp"].max(),
            "region": grp["region"].iloc[0]}
    cs_hale.append({**base, "slope": s_h, "intercept": b_h, "r2": r_h**2})
    cs_hap.append({**base,  "slope": s_c, "intercept": b_c, "r2": r_c**2})

cs_hale = pd.DataFrame(cs_hale)
cs_hap  = pd.DataFrame(cs_hap)

print(f"\nCountries with ≥{MIN_PERIODS} periods: {len(cs_hale)}")
print(f"HALE index — median slope: {cs_hale['slope'].median():.1f}, "
      f"% positive: {(cs_hale['slope']>0).mean()*100:.1f}%")
print(f"Cantril     — median slope: {cs_hap['slope'].median():.2f}, "
      f"% positive: {(cs_hap['slope']>0).mean()*100:.1f}%")
for region, rg in cs_hale.groupby("region"):
    print(f"  {region}: median={rg['slope'].median():.1f}, n={len(rg)}, "
          f"% pos={(rg['slope']>0).mean()*100:.0f}%")

# ---------------------------------------------------------------------------
# Chart 2: Within-country trendlines
# ---------------------------------------------------------------------------

slope_vals = cs_hale["slope"].values
vmax = np.percentile(np.abs(slope_vals), 95)
norm = plt.Normalize(vmin=-vmax, vmax=vmax)
cmap = plt.cm.RdBu

fig, ax = plt.subplots(figsize=(11, 6))
for _, row in cs_hale.iterrows():
    color = cmap(norm(row["slope"]))
    x = np.linspace(row["log_gdp_min"], row["log_gdp_max"], 50)
    y = row["intercept"] + row["slope"] * x
    ax.plot(x, y, color=color, alpha=0.55, lw=1.2)

x_all = np.linspace(df["log_gdp"].min(), df["log_gdp"].max(), 200)
ax.plot(x_all, intercept_p + slope_p * x_all, color="black", lw=2.2, ls="--",
        label=f"Pooled OLS  β={slope_p:.1f}")

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02, shrink=0.85)
cbar.set_label("Within-country slope", fontsize=11)

dollar_xticks(ax)
ax.grid(axis="y", ls="--", alpha=0.4)
ax.set_xlabel("GDP per capita (2021 int'l $, PPP, log scale)", fontsize=12)
ax.set_ylabel("Lifetime HALE wellbeing index\n(Cantril score × healthy life expectancy)", fontsize=12)
ax.set_title(
    f"Within-country trends: lifetime HALE wellbeing vs GDP, {len(cs_hale)} countries\n"
    "Each line is a country-specific OLS fit; color encodes slope (red = negative, blue = positive)",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "02h_country_trendlines_hale.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02h_country_trendlines_hale.png")

# ---------------------------------------------------------------------------
# Charts 3 & 4: KDE — Cantril (4-period) and lifetime HALE
# ---------------------------------------------------------------------------

usa_slope_hap  = cs_hap.loc[cs_hap["entity"]  == USA, "slope"].values[0]
usa_pct_hap    = (cs_hap["slope"]  < usa_slope_hap).mean()  * 100
usa_slope_hale = cs_hale.loc[cs_hale["entity"] == USA, "slope"].values[0]
usa_pct_hale   = (cs_hale["slope"] < usa_slope_hale).mean() * 100

print(f"\nUSA Cantril slope (4-period):    β={usa_slope_hap:.2f}  ({usa_pct_hap:.0f}th pct)")
print(f"USA lifetime HALE slope:         β={usa_slope_hale:.1f}  ({usa_pct_hale:.0f}th pct)")


def kde_chart(slopes, usa_slope, usa_pct, xlabel, title, fname, color="#2c7bb6"):
    p025 = np.percentile(slopes, 2.5)
    p975 = np.percentile(slopes, 97.5)
    slopes_w = np.clip(slopes, p025, p975)

    kde = gaussian_kde(slopes_w, bw_method="silverman")
    lo, hi = slopes_w.min(), slopes_w.max()
    x_kde = np.linspace(lo, hi, 500)
    y_kde = kde(x_kde)

    median_s = np.median(slopes)
    pct_pos  = (slopes > 0).mean() * 100

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(x_kde, y_kde, color=color, lw=2.2)
    ax.fill_between(x_kde, y_kde, alpha=0.2, color=color)

    ax.axvline(0, color="gray", lw=1.2, ls="--", alpha=0.7, label="β = 0")
    ax.axvline(median_s, color="#555555", lw=1.5, ls=":",
               label=f"Median  β = {median_s:.1f}")

    usa_x = np.clip(usa_slope, p025, p975)
    ax.axvline(usa_x, color=USA_COLOR, lw=2.5, zorder=10,
               label=f"United States  β = {usa_slope:.1f}  ({usa_pct:.0f}th pct)")
    ax.axvline(usa_x, color=USA_EC, lw=3.5, zorder=9, alpha=0.25)

    ax.set_xlim(lo, hi)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        f"{title}\n"
        f"{len(slopes)} countries, ≥{MIN_PERIODS} periods; {pct_pos:.0f}% positive  "
        f"|  Winsorized at 2.5th / 97.5th percentiles",
        fontsize=13, fontweight="bold"
    )
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=9.5, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUTPUT / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fname}")


kde_chart(
    slopes    = cs_hap["slope"].values,
    usa_slope = usa_slope_hap,
    usa_pct   = usa_pct_hap,
    xlabel    = "Within-country slope (Cantril ladder points per log-point of GDP)",
    title     = "Distribution of within-country slopes: life satisfaction vs GDP (4 periods)",
    fname     = "03h_slope_kde_happiness.png",
)

kde_chart(
    slopes    = cs_hale["slope"].values,
    usa_slope = usa_slope_hale,
    usa_pct   = usa_pct_hale,
    xlabel    = "Within-country slope (lifetime HALE wellbeing index per log-point of GDP)",
    title     = "Distribution of within-country slopes: lifetime HALE wellbeing vs GDP",
    fname     = "04h_slope_kde_hale.png",
)

# ---------------------------------------------------------------------------
# Summary comparison with total-LE version
# ---------------------------------------------------------------------------

print("\n── Comparison summary ──")
print(f"                        Total LE (5 periods)   HALE (4 periods)")
print(f"Observations:           733                    {len(df)}")
print(f"Countries (slopes):     148                    {len(cs_hale)}")
print(f"Pooled OLS R²:          0.760                  {r2_p:.3f}")
print(f"Median within-slope:    97.1                   {cs_hale['slope'].median():.1f}")
print(f"% positive slopes:      72%                    {(cs_hale['slope']>0).mean()*100:.0f}%")
print(f"USA percentile:         13th                   {usa_pct_hale:.0f}th")

# HALE vs total LE: how big is the gap?
le  = pd.read_csv(DATA_ROOT / "life-expectancy (1)/life-expectancy.csv")
le  = le.rename(columns={"Life expectancy": "life_exp"})
both = (hale.merge(le[["Entity","Code","Year","life_exp"]], on=["Entity","Code","Year"])
            .dropna(subset=["hale","life_exp"]))
both["gap"] = both["life_exp"] - both["hale"]
print(f"\nAverage LE vs HALE gap (all country-years): {both['gap'].mean():.1f} years")
print(f"Gap by income proxy (GDP decile) — would need merge, skipping.")
print(f"\nUSA HALE vs LE in the panel:")
usa_le  = pd.read_csv(DATA_ROOT / "life-expectancy (1)/life-expectancy.csv")
usa_le  = usa_le.rename(columns={"Life expectancy": "life_exp"})
usa_hale_data = hale[hale["Entity"] == "United States"].sort_values("Year")
usa_le_data   = usa_le[usa_le["Entity"] == "United States"].sort_values("Year")
merged_usa = usa_hale_data.merge(usa_le_data[["Entity","Code","Year","life_exp"]], on=["Entity","Code","Year"])
for p in PERIODS:
    window = [p-2, p-1, p]
    sub = merged_usa[merged_usa["Year"].isin(window)]
    print(f"  Period {p}: HALE={sub['hale'].mean():.1f}, LE={sub['life_exp'].mean():.1f}, "
          f"gap={sub['life_exp'].mean()-sub['hale'].mean():.1f} yrs")
