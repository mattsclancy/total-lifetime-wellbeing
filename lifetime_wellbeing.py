"""
Total lifetime wellbeing: Cantril ladder × life expectancy vs GDP per capita.

Uses five non-overlapping periods (2012, 2015, 2018, 2021, 2024), matching the
Cantril 3-year rolling-average windows. GDP and life expectancy are averaged over
the same three-year window as each Cantril period.

Charts produced:
  1. Pooled scatter: lifetime wellbeing index vs mean log GDP, all country-periods
  2. Within-country trendlines colored by slope
  3. Histogram of within-country slopes (with region breakdown)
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

# Non-overlapping period end-years matching the Cantril 3-year rolling windows
PERIODS = [2012, 2015, 2018, 2021, 2024]

# ---------------------------------------------------------------------------
# Load raw data
# ---------------------------------------------------------------------------

gdp = pd.read_csv(DATA_ROOT / "gdp-per-capita-worldbank (1)/gdp-per-capita-worldbank.csv")
hap = pd.read_csv(DATA_ROOT / "happiness-cantril-ladder (1)/happiness-cantril-ladder.csv")
le  = pd.read_csv(DATA_ROOT / "life-expectancy (1)/life-expectancy.csv")

gdp = gdp.rename(columns={"GDP per capita": "gdp", "World region according to OWID": "region"})
hap = hap.rename(columns={"Self-reported life satisfaction": "cantril"})
le  = le.rename(columns={"Life expectancy": "life_exp"})

# Drop OWID aggregate rows
for df in [gdp, hap, le]:
    mask = df["Code"].notna() & ~df["Code"].fillna("").str.startswith("OWID")
    df.drop(df[~mask].index, inplace=True)

# ---------------------------------------------------------------------------
# Build period panel
# For each period end-year p, the Cantril value at year p represents the
# 3-year survey average (p-2, p-1, p). Average GDP and LE over the same window.
# ---------------------------------------------------------------------------

records = []
for p in PERIODS:
    window = [p - 2, p - 1, p]

    # Cantril: take the value published at year p
    hap_p = hap[hap["Year"] == p][["Entity", "Code", "cantril"]].copy()

    # GDP: geometric mean over window (average of log values, then exp)
    gdp_w = gdp[gdp["Year"].isin(window)].groupby(["Entity", "Code"])["gdp"].apply(
        lambda x: np.exp(np.log(x[x > 0]).mean()) if (x > 0).any() else np.nan
    ).reset_index().rename(columns={"gdp": "gdp_mean"})

    # LE: arithmetic mean over window
    le_w = le[le["Year"].isin(window)].groupby(["Entity", "Code"])["life_exp"].mean().reset_index()

    # Region from GDP table (stable per country)
    region_map = gdp[gdp["Year"] == p][["Code", "region"]].drop_duplicates("Code")

    merged = (
        hap_p
        .merge(gdp_w,      on=["Entity", "Code"], how="inner")
        .merge(le_w,       on=["Entity", "Code"], how="inner")
        .merge(region_map, on="Code",              how="left")
    )
    merged["period"] = p
    records.append(merged)

df = pd.concat(records, ignore_index=True)
df = df.dropna(subset=["cantril", "gdp_mean", "life_exp"])
df = df[df["gdp_mean"] > 0]

df["log_gdp"]     = np.log(df["gdp_mean"])
df["lifetime_wb"] = df["cantril"] * df["life_exp"]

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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_ols_line(ax, x, y, color="black", lw=2.2, label=None):
    mask = np.isfinite(x) & np.isfinite(y)
    slope, intercept, r, p_val, _ = stats.linregress(x[mask], y[mask])
    xr = np.linspace(x[mask].min(), x[mask].max(), 200)
    ax.plot(xr, intercept + slope * xr, color=color, lw=lw, ls="--",
            label=label or f"OLS  β={slope:.1f},  R²={r**2:.2f}")
    return slope, intercept, r**2


def legend_patches(ax, loc="lower right"):
    patches = [mpatches.Patch(color=c, label=r) for r, c in REGION_COLORS.items()]
    ax.legend(handles=patches, fontsize=8, framealpha=0.9, loc=loc)


def dollar_xticks(ax):
    ticks = ax.get_xticks()
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"${np.exp(t):,.0f}" for t in ticks], fontsize=9)


# ---------------------------------------------------------------------------
# Chart 1: Pooled scatter — lifetime wellbeing vs mean log GDP
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))
ax.scatter(df["log_gdp"], df["lifetime_wb"],
           c=df["color"], s=16, alpha=0.55, linewidths=0.3, edgecolors="white",
           rasterized=True)
slope_p, intercept_p, r2_p = add_ols_line(ax, df["log_gdp"].values, df["lifetime_wb"].values)
legend_patches(ax)
dollar_xticks(ax)
ax.grid(axis="both", ls="--", alpha=0.35)
ax.set_xlabel("GDP per capita (2021 int'l $, PPP, log scale — 3-yr geometric mean)", fontsize=12)
ax.set_ylabel("Lifetime wellbeing index\n(Cantril score × life expectancy at birth)", fontsize=12)
ax.set_title(
    "Lifetime wellbeing index vs GDP per capita\n"
    f"Pooled OLS across {df['Entity'].nunique()} countries, 5 periods (2012–2024)",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=8, framealpha=0.9, loc="lower right")
plt.tight_layout()
fig.savefig(OUTPUT / "01_lifetime_wb_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_lifetime_wb_scatter.png")

# ---------------------------------------------------------------------------
# Build within-country slopes
# ---------------------------------------------------------------------------

MIN_PERIODS = 3
country_slopes = []

for (entity, code), grp in df.groupby(["Entity", "Code"]):
    if len(grp) < MIN_PERIODS:
        continue
    s, b, r, p_val, se = stats.linregress(grp["log_gdp"], grp["lifetime_wb"])
    country_slopes.append({
        "entity": entity, "code": code,
        "slope": s, "intercept": b, "r2": r**2, "n": len(grp),
        "log_gdp_min": grp["log_gdp"].min(),
        "log_gdp_max": grp["log_gdp"].max(),
        "region": grp["region"].iloc[0],
    })

cs = pd.DataFrame(country_slopes)
print(f"\nCountries with ≥{MIN_PERIODS} periods: {len(cs)}")
print(f"Median within-country slope: {cs['slope'].median():.1f}")
print(f"% positive: {(cs['slope'] > 0).mean()*100:.1f}%")
for region, rg in cs.groupby("region"):
    print(f"  {region}: median={rg['slope'].median():.1f}, n={len(rg)}, "
          f"% pos={(rg['slope']>0).mean()*100:.0f}%")

# ---------------------------------------------------------------------------
# Chart 2: Within-country trendlines colored by slope
# ---------------------------------------------------------------------------

slope_vals = cs["slope"].values
vmax = np.percentile(np.abs(slope_vals), 95)
norm = plt.Normalize(vmin=-vmax, vmax=vmax)
cmap = plt.cm.RdBu

fig, ax = plt.subplots(figsize=(11, 6))

for _, row in cs.iterrows():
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
ax.set_ylabel("Lifetime wellbeing index\n(Cantril score × life expectancy at birth)", fontsize=12)
ax.set_title(
    f"Within-country trends: lifetime wellbeing vs GDP, {len(cs)} countries\n"
    "Each line is a country-specific OLS fit; color encodes slope (red = negative, blue = positive)",
    fontsize=13, fontweight="bold"
)
ax.legend(fontsize=9.5, framealpha=0.9)
plt.tight_layout()
fig.savefig(OUTPUT / "02_country_trendlines.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_country_trendlines.png")

# ---------------------------------------------------------------------------
# Chart 3 & 4: KDE of within-country slopes — happiness alone and lifetime WB
# Identical styling for direct comparison when toggling between charts.
# ---------------------------------------------------------------------------
from scipy.stats import gaussian_kde

USA       = "United States"
USA_COLOR = "#FFD700"
USA_EC    = "black"

# ── Also compute happiness-only within-country slopes on the same panel ──
cs_hap = []
for (entity, code), grp in df.groupby(["Entity", "Code"]):
    if len(grp) < MIN_PERIODS:
        continue
    s, b, r, p_val, se = stats.linregress(grp["log_gdp"], grp["cantril"])
    cs_hap.append({"entity": entity, "slope": s, "region": grp["region"].iloc[0]})
cs_hap = pd.DataFrame(cs_hap)

usa_slope_hap = cs_hap.loc[cs_hap["entity"] == USA, "slope"].values[0]
usa_pct_hap   = (cs_hap["slope"] < usa_slope_hap).mean() * 100
usa_slope_lw  = cs.loc[cs["entity"] == USA, "slope"].values[0]
usa_pct_lw    = (cs["slope"] < usa_slope_lw).mean() * 100

print(f"\nUSA happiness slope:       β={usa_slope_hap:.2f}  ({usa_pct_hap:.0f}th pct)")
print(f"USA lifetime WB slope:     β={usa_slope_lw:.1f}  ({usa_pct_lw:.0f}th pct)")


def kde_chart(slopes, usa_slope, usa_pct, xlabel, title, fname,
              xlim=None, color="#2c7bb6"):
    """Plot a single KDE distribution chart with USA and β=0 marked."""
    # Winsorize for display at 2.5 / 97.5
    p025 = np.percentile(slopes, 2.5)
    p975 = np.percentile(slopes, 97.5)
    slopes_w = np.clip(slopes, p025, p975)

    kde = gaussian_kde(slopes_w, bw_method="silverman")
    lo, hi = xlim if xlim else (slopes_w.min() - abs(slopes_w.min()) * 0.05,
                                slopes_w.max() + abs(slopes_w.max()) * 0.05)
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
    slopes   = cs_hap["slope"].values,
    usa_slope = usa_slope_hap,
    usa_pct   = usa_pct_hap,
    xlabel    = "Within-country slope (Cantril ladder points per log-point of GDP)",
    title     = "Distribution of within-country slopes: life satisfaction vs GDP",
    fname     = "03_slope_kde_happiness.png",
)

kde_chart(
    slopes    = cs["slope"].values,
    usa_slope = usa_slope_lw,
    usa_pct   = usa_pct_lw,
    xlabel    = "Within-country slope (lifetime wellbeing index per log-point of GDP)",
    title     = "Distribution of within-country slopes: lifetime wellbeing vs GDP",
    fname     = "04_slope_kde_lifetime_wb.png",
)
