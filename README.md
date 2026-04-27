# A Lifetime Wellbeing Index: Happiness Weighted by Life Expectancy

Code for the blog post [A Lifetime Wellbeing Index: Happiness Weighted by Life Expectancy](https://mattsclancy.github.io/2026/04/27/total-lifetime-wellbeing.html) at mattsclancy.github.io.

The analysis constructs a composite index (Cantril ladder score × life expectancy at birth), plots it against GDP per capita across a 156-country panel, examines within-country trends, decomposes index changes into happiness and LE contributions, and compares results using healthy life expectancy (HALE) as an alternative.

## Scripts

| Script | What it does |
|---|---|
| `lifetime_wellbeing.py` | Main analysis: pooled scatter, within-country trendlines, KDE distributions (charts 01–04) |
| `lifetime_wellbeing_hale.py` | HALE version: same charts using healthy life expectancy, 4 periods 2012–2021 (charts 01h–04h) |
| `decomposition.py` | Decomposes ΔLW into LE and happiness contributions; scatter and share histogram (charts 05–06) |

## Data

All data files are included in the repo under `data/`.

| File | Source |
|---|---|
| `happiness-cantril-ladder.csv` | [World Happiness Report via Our World in Data](https://ourworldindata.org/grapher/happiness-cantril-ladder) — Cantril ladder score (0–10), 3-year rolling averages |
| `gdp-per-capita-worldbank.csv` | [World Bank via Our World in Data](https://ourworldindata.org/grapher/gdp-per-capita-worldbank) — GDP per capita, 2021 int'l $ PPP |
| `life-expectancy.csv` | [Our World in Data](https://ourworldindata.org/grapher/life-expectancy) — Life expectancy at birth (years) |
| `healthy-life-expectancy-at-birth.csv` | [Our World in Data](https://ourworldindata.org/grapher/healthy-life-expectancy) — Healthy life expectancy (HALE) at birth (years) |

The panel uses five non-overlapping periods (2012, 2015, 2018, 2021, 2024). For each period, the Cantril score is taken at the period year (itself a 3-year survey average), while GDP and life expectancy are averaged over the same three-year window (GDP as a geometric mean, LE as an arithmetic mean). The HALE version is limited to four periods (2012–2021) because HALE data ends at 2021.

## Dependencies

```
pip install pandas numpy matplotlib scipy
```

Python 3.9+.

## Output

Charts are saved to `output/`. Charts used in the blog post:

| File | Description |
|---|---|
| `output/01_lifetime_wb_scatter.png` | Pooled scatter: LW index vs log GDP, 5 periods |
| `output/02_country_trendlines.png` | Within-country OLS trendlines colored by slope |
| `output/03_slope_kde_happiness.png` | KDE of within-country Cantril slopes, USA marked |
| `output/04_slope_kde_lifetime_wb.png` | KDE of within-country LW slopes, USA marked |
| `output/05_decomposition_scatter.png` | LE vs happiness contributions to ΔLW, all countries |
| `output/06_decomposition_shares.png` | Distribution of LE share of ΔLW |
| `output/04h_slope_kde_hale.png` | KDE of within-country HALE-LW slopes, USA marked |
