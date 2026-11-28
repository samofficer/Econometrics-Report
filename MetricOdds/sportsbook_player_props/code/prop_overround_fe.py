"""
Sportsbook pricing of NFL passing props: pre-kickoff panel, fixed-effects
regression, and the play-by-play match.

Usage (from the repository folder):
    python prop_overround_fe.py
or with explicit paths:
    python prop_overround_fe.py PairedOdds_with_Game_ID.xlsx "nfl_playbyplay_full_teams_updated(RAW).csv"

Requires: pandas, numpy, statsmodels, openpyxl
"""
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from cleaning import relabel_books, repair_play_times

ODDS_PATH = sys.argv[1] if len(sys.argv) > 2 else "PairedOdds_with_Game_ID.xlsx"
PBP_PATH = sys.argv[2] if len(sys.argv) > 2 else "nfl_playbyplay_full_teams_updated(RAW).csv"
REF_BOOK, REF_MARKET = "Caesars", "yds"


# ---------------------------------------------------------------------------
# 0. Play-by-play: clean wall-clock times, first and last play of each game
# ---------------------------------------------------------------------------
pbp = pd.read_csv(PBP_PATH, low_memory=False)

# Wall-clock repair: see repair_play_times in cleaning.py for the rule.
pbp["wc"], _ = repair_play_times(pbp)
first_play = pbp.groupby("Game ID")["wc"].min()


# ---------------------------------------------------------------------------
# 1. Load odds, fix known data problems, separate pre-kickoff quotes
# ---------------------------------------------------------------------------
odds = pd.read_excel(ODDS_PATH).dropna(subset=["Overround"])
odds["Bookmaker"] = relabel_books(odds["Bookmaker"])     # William Hill (US) -> Caesars
odds["mk"] = odds["Market"].str.replace("player_pass_", "")

# Odds use full names ("Patrick Mahomes"); play descriptions use "P.Mahomes".
def short_name(full):
    full = re.sub(r"\(.*?\)", "", full).replace(" II", "").strip()   # "(BAL)", "II"
    parts = full.split()
    return parts[0][0].upper() + "." + parts[-1].capitalize() if len(parts) > 1 else full

def normalise(qb):
    first, last = qb.split(".", 1)
    return first + "." + last.capitalize()

# "Zach Wislon" is a typo for Zach Wilson. A few rows sit under the wrong game
# (for example Bryce Young and Jordan Love listed under Lions at Vikings) or
# belong to a player who never played. A player-game is kept only if the
# player's name appears in that game's play-by-play.
odds["Player"] = odds["Player"].replace({"Zach Wislon": "Zach Wilson"})
named = (pbp["Description"].fillna("").str.findall(r"\b([A-Z][\w']*\.[\w'\-]+)")
         .explode().dropna())
named = set(zip(pbp.loc[named.index, "Game ID"], named.map(normalise)))
odds["qb"] = odds["Player"].map(short_name)
in_game = pd.Series([(g, p) in named for g, p in zip(odds["Game_ID"], odds["qb"])],
                    index=odds.index)
print(f"Odds rows dropped (player not in that game's play-by-play): {int((~in_game).sum())}\n")
odds = odds[in_game].copy()

# Timestamp is the snapshot time in UTC. Market Update is in Eastern time,
# so convert it to UTC before comparing the two.
odds["upd_utc"] = (
    odds["Market Update"]
    .dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    .dt.tz_convert("UTC")
    .dt.tz_localize(None)
)

# Kickoff is the first play of the game, which is the opening kickoff in all
# 285 games and falls at the scheduled start time. The first odds snapshot is
# not used: on busy days collection started at 1pm Eastern for every game, so
# for late games it is hours before kickoff, and in a few games collection
# started after the game had begun. The first snapshot is only a fallback if
# a game had no play times.
odds["first_snapshot"] = odds.groupby("Game_ID")["Timestamp"].transform("min")
odds["first_play"] = odds["Game_ID"].map(first_play)
odds["kickoff"] = odds["first_play"].fillna(odds["first_snapshot"])
odds["mins_from_kickoff"] = (odds["upd_utc"] - odds["kickoff"]).dt.total_seconds() / 60
odds["pregame"] = odds["mins_from_kickoff"] <= 0

print("Share of rows quoted before kickoff, by book")
print(odds.groupby("Bookmaker")["pregame"].mean().round(3), "\n")


# ---------------------------------------------------------------------------
# 2. Build the closing main-line panel: one row per book x player x market x game
# ---------------------------------------------------------------------------
key = ["Game_ID", "Player", "Market", "Bookmaker"]
pre = odds[odds["pregame"]].copy()

# Keep each book's last update before kickoff for that player-market-game.
pre = pre[pre["upd_utc"] == pre.groupby(key)["upd_utc"].transform("max")]
pre = pre.drop_duplicates(key + ["Point"])

# Some books post alternate lines. The main line is the one whose de-vigged
# over probability is closest to 50%.
pre["p_over_fair"] = pre["BreakEvenOver"] / (pre["BreakEvenOver"] + pre["BreakEvenUnder"])
pre["dist_from_even"] = (pre["p_over_fair"] - 0.5).abs()
# Ties are broken by the lower line, so the result never depends on row order.
panel = (pre.sort_values(["dist_from_even", "Point"], kind="mergesort")
         .drop_duplicates(key).copy())


# A product is one quarterback-market-game. Every book quoting it is pricing
# the same bet.
panel["product"] = panel["Game_ID"] + "|" + panel["Player"] + "|" + panel["mk"]

print("Mean closing overround, main line")
mean_or = panel.groupby(["mk", "Bookmaker"])["Overround"].mean().unstack()
print(mean_or.round(4), "\n")
(mean_or * 100).to_csv("part1_mean_overround.csv")      # percent; used by data_appendix.py


# ---------------------------------------------------------------------------
# 3. Fixed-effects regression
#    Overround = book + book x market + product FE + error, clustered by game
# ---------------------------------------------------------------------------
# Products quoted by a single book carry no within-product variation.
reg = panel[panel.groupby("product")["Bookmaker"].transform("size") >= 2].copy()

# Book dummies (reference book omitted).
book_d = pd.get_dummies(reg["Bookmaker"]).astype(float).drop(columns=REF_BOOK)

# Book x market dummies (reference book and reference market omitted).
inter = pd.get_dummies(reg["Bookmaker"] + "|" + reg["mk"]).astype(float)
inter = inter[[c for c in inter.columns
               if not c.startswith(REF_BOOK + "|") and not c.endswith("|" + REF_MARKET)]]

X = pd.concat([book_d, inter], axis=1)

# Within transformation: subtracting each product's mean from y and from every
# regressor is equivalent to including one dummy per product.
def demean(df, groups):
    return df - df.groupby(groups).transform("mean")

y_w = reg["Overround"] - reg.groupby("product")["Overround"].transform("mean")
X_w = demean(X, reg["product"])

fe = sm.OLS(y_w, X_w).fit(cov_type="cluster", cov_kwds={"groups": reg["Game_ID"]})

print(f"Observations: {len(reg)}, products: {reg['product'].nunique()}, "
      f"games (clusters): {reg['Game_ID'].nunique()}")
pd.DataFrame([{"quotes": len(reg), "products": reg["product"].nunique(),
               "games": reg["Game_ID"].nunique()}]).to_csv("part1_sample.csv", index=False)
print("Coefficients in percentage points of overround")
print(pd.DataFrame({"coef": fe.params * 100, "se": fe.bse * 100, "t": fe.tvalues}).round(3), "\n")

# Joint test that every book x market term is zero.
def wald(columns):
    R = np.zeros((len(columns), X.shape[1]))
    for i, c in enumerate(columns):
        R[i, X.columns.get_loc(c)] = 1
    w = fe.wald_test(R, scalar=True, use_f=True)
    return float(w.statistic), float(w.pvalue)

F_all, p = wald(list(inter.columns))
print(f"All book x market terms = 0:  F = {F_all:.1f}, p = {p:.2e}")
F_book = {}
for b in book_d.columns:
    F, p = wald([c for c in inter.columns if c.startswith(b + "|")])
    F_book[b] = (F, p)
    print(f"  {b:<11} F = {F:7.1f}, p = {p:.2e}")

within_r2 = 1 - fe.ssr / (y_w ** 2).sum()
book_only = sm.OLS(y_w, demean(book_d, reg["product"])).fit()
book_only_r2 = 1 - book_only.ssr / (y_w ** 2).sum()
print(f"Within R2 with interactions: {within_r2:.3f}; book effects only: {book_only_r2:.3f}\n")


# ---------------------------------------------------------------------------
# 4. Play-by-play: quarterback stat lines from the play descriptions
# ---------------------------------------------------------------------------
passes = pbp[pbp["Play Type"] == "pass"]

PASSER = re.compile(r"([A-Z][\w']*\.[\w'\-]+) (pass|spikes)")

def parse_pass(desc):
    """Return the passer and stat contributions of one pass play, or None."""
    # If a review overturned the call, the text after it is the final ruling.
    if "overturned." in desc:
        desc = desc.split("overturned.", 1)[-1]
    if "No Play" in desc:                       # nullified by penalty
        return None
    m = PASSER.search(desc)
    if not m:                                   # sacks and scrambles have no "X pass"
        return None
    qb = m.group(1)
    if m.group(2) == "spikes":                  # a spike is an incomplete attempt
        return dict(qb=qb, att=1, cmp=0, yds=0, td=0, ints=0)

    incomplete = "incomplete" in desc
    intercepted = "INTERCEPTED" in desc
    complete = (" complete" in desc) and not incomplete
    if not (incomplete or intercepted or complete):
        return None

    yards = 0
    if complete:
        g = re.search(r"Gain of (-?\d+) yards", desc)
        yards = int(g.group(1)) if g else 0
    td = int(complete and "TOUCHDOWN" in desc and "FUMBLES" not in desc)
    return dict(qb=qb, att=1, cmp=int(complete), yds=yards, td=td, ints=int(intercepted))

rows = []
for game_id, desc in zip(passes["Game ID"], passes["Description"]):
    r = parse_pass(desc)
    if r:
        r["Game_ID"] = game_id
        rows.append(r)

qb_game = (
    pd.DataFrame(rows)
    .groupby(["Game_ID", "qb"])
    .agg(att=("att", "sum"), cmp=("cmp", "sum"), yds=("yds", "sum"),
         td=("td", "sum"), ints=("ints", "sum"), lng=("yds", "max"))
    .reset_index()
)


# ---------------------------------------------------------------------------
# 5. Match stat lines to the odds panel
# ---------------------------------------------------------------------------
qb_game["qb"] = qb_game["qb"].map(normalise)

matched = panel.merge(qb_game, on=["Game_ID", "qb"], how="left")

stat_for_market = {"yds": "yds", "tds": "td", "completions": "cmp",
                   "attempts": "att", "interceptions": "ints",
                   "longest_completion": "lng"}
matched["realized"] = np.nan
for mk, col in stat_for_market.items():
    matched.loc[matched["mk"] == mk, "realized"] = matched.loc[matched["mk"] == mk, col]
matched["over_hit"] = np.where(matched["realized"].isna(), np.nan,
                               (matched["realized"] > matched["Point"]).astype(float))
print(f"Share of panel matched to a stat line: {matched['realized'].notna().mean():.4f}")

# Calibration: implied over probability against how often the over hit,
# one observation per product so each outcome is counted once.
prod = (matched.dropna(subset=["over_hit"])
        .groupby(["product", "mk", "Game_ID"])
        .agg(implied=("p_over_fair", "mean"), actual=("over_hit", "mean"))
        .reset_index())
cal = prod.groupby("mk").agg(n=("actual", "size"), implied=("implied", "mean"),
                             actual=("actual", "mean"))
cal["z"] = (cal["actual"] - cal["implied"]) / np.sqrt(cal["actual"] * (1 - cal["actual"]) / cal["n"])
print(cal.round(3), "\n")


# ---------------------------------------------------------------------------
# 6. Game-level conditions from the play-by-play, interacted with book
# ---------------------------------------------------------------------------
game = (pbp.groupby("Game ID")
        .agg(temp=("Temperature", "first"), wind=("Wind Speed", "first"),
             cond=("Weather Condition", "first"), venue=("Venue", "first"),
             game_type=("Game Type", "first"), first_play=("wc", "min"))
        .reset_index().rename(columns={"Game ID": "Game_ID"}))

# Fixed and retractable roofs, coded by hand from the venue name.
ROOFED = ["AT&T", "Allegiant", "Caesars Superdome", "Ford Field", "Lucas Oil",
          "Mercedes-Benz", "NRG", "SoFi", "State Farm", "U.S. Bank"]
game["dome"] = game["venue"].apply(lambda v: any(x in v for x in ROOFED)).astype(int)
game["windy"] = ((game["wind"] >= 15) & (game["dome"] == 0)).astype(int)
game["cold"] = ((game["temp"] <= 35) & (game["dome"] == 0)).astype(int)
game["precip"] = (game["cond"].fillna("")
                  .str.contains("rain|snow|drizzle|storm", case=False).astype(int))
et = game["first_play"].dt.tz_localize("UTC").dt.tz_convert("America/New_York")
game["prime"] = ((et.dt.hour >= 19) | et.dt.dayofweek.isin([0, 3])).astype(int)
game["playoff"] = (game["game_type"] == "playoff").astype(int)

# These are constant within a game, so on their own the product fixed effect
# would absorb them. Interacted with book, they ask whether a book's margin on
# the same bet differs from Caesars' more (or less) in games with that
# condition. Same design as section 3: product fixed effects, book x market
# terms, clustered by game.
pw = reg.join(game.set_index("Game_ID")[["windy", "cold", "precip", "prime", "playoff", "dome"]],
               on="Game_ID")   # keeps reg's row index
# The Part 1 estimation sample with game conditions, for the summary statistics
# table in data_appendix.py.
pw[["Game_ID", "product", "Bookmaker", "mk", "Overround", "windy", "cold", "precip", "prime",
    "playoff", "dome"]].to_csv("part1_panel.csv", index=False)
print("Game conditions: change in each book's margin relative to Caesars, pp (t)")
cond_res, cond_games = {}, {}
for v in ["windy", "cold", "precip", "prime", "playoff", "dome"]:
    Xc = pd.concat([X, pd.DataFrame({f"{b}x{v}": (pw["Bookmaker"] == b) * pw[v]
                                      for b in book_d.columns})], axis=1)
    m = sm.OLS(y_w, demean(Xc, reg["product"])).fit(cov_type="cluster",
                                                    cov_kwds={"groups": reg["Game_ID"]})
    out = {b: f"{m.params[f'{b}x{v}']*100:+.3f} (t={m.tvalues[f'{b}x{v}']:.1f})"
           for b in book_d.columns}
    print(f"  {v:<8} games: {pw.loc[pw[v] == 1, 'Game_ID'].nunique():>3} | {out}")
    cond_res[v] = {b: (m.params[f"{b}x{v}"] * 100, m.tvalues[f"{b}x{v}"]) for b in book_d.columns}
    cond_games[v] = pw.loc[pw[v] == 1, "Game_ID"].nunique()

# The Super Bowl is the only February game.
sb = reg[reg["kickoff"] >= pd.Timestamp("2024-02-01")]
print("\nSuper Bowl: mean main-line overround by book (%), "
      f"{sb['product'].nunique()} products:",
      (sb.groupby("Bookmaker")["Overround"].mean() * 100).round(2).to_dict())
print("Rest of season:", (reg[reg["kickoff"] < pd.Timestamp("2024-02-01")]
                          .groupby("Bookmaker")["Overround"].mean() * 100).round(2).to_dict())


# ---------------------------------------------------------------------------
# 7. LaTeX tables for the Results section (written to results_tables/)
# ---------------------------------------------------------------------------
from pathlib import Path
TAB = Path("results_tables")
TAB.mkdir(exist_ok=True)
BOOKS4 = list(book_d.columns)


def thou(x):
    """Integer with a LaTeX thousands separator."""
    return f"{int(x):,}".replace(",", "{,}")


def star(t):
    return "^{**}" if abs(t) >= 1.96 else ("^{*}" if abs(t) >= 1.645 else "")


def table(name, caption, label, colspec, header, rows, note=None, size="small", extra=""):
    lines = ["% Generated by prop_overround_fe.py", r"\begin{table}[H]", r"\centering",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\{size}", extra,
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule"]
    lines += [r + r" \\" for r in rows] + [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", rf"\begin{{minipage}}{{0.92\linewidth}}\footnotesize {note}\end{{minipage}}"]
    lines.append(r"\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(l for l in lines if l) + "\n", encoding="utf-8")


# Table 4: each book's overround minus Caesars' on the same product, by market.
# Passing yards is alpha_b; every other market is alpha_b + delta_bm, with its
# clustered standard error from the covariance of the two coefficients.
V = fe.cov_params()


def diff_from_caesars(b, mk):
    if mk == REF_MARKET:
        est, var = fe.params[b], V.loc[b, b]
    else:
        i = f"{b}|{mk}"
        est = fe.params[b] + fe.params[i]
        var = V.loc[b, b] + V.loc[i, i] + 2 * V.loc[b, i]
    return est * 100, np.sqrt(var) * 100


MK_ROWS = [(REF_MARKET, "Passing yards"), ("tds", "Touchdowns"), ("completions", "Completions"),
           ("attempts", "Attempts"), ("interceptions", "Interceptions"),
           ("longest_completion", "Longest completion")]
rows = [r"\multicolumn{5}{@{}l}{\textit{A. Overround minus Caesars' on the same product}}"]
for mk, lab in MK_ROWS:
    cells = [diff_from_caesars(b, mk) for b in BOOKS4]
    rows.append(rf"\quad {lab} & " + " & ".join(f"${e:+.2f}{star(e / se)}$" for e, se in cells))
    rows.append(" & " + " & ".join(f"({se:.2f})" for e, se in cells))
rows.append(r"\midrule \multicolumn{5}{@{}l}{\textit{B. Same difference from Caesars in all six markets?}}")
rows.append(r"\quad $F$ statistic & " + " & ".join(f"{F_book[b][0]:.1f}" for b in BOOKS4))
rows.append(r"\quad $p$-value & " + " & ".join(
    "$<0.001$" if F_book[b][1] < 0.001 else f"{F_book[b][1]:.3f}" for b in BOOKS4))
table("tab_m1", "Model 1, pregame overround of each book relative to Caesars. Panel A gives, for each market, the "
      "book's closing main-line overround minus Caesars' on the same product, in percentage points, with "
      r"standard errors clustered by game in parentheses. A negative number means the book is cheaper than Caesars. "
      r"The passing-yards row is $\alpha_b$ and every other row is $\alpha_b + \delta_{bm}$. Panel B tests whether "
      r"the book's difference from Caesars is the same in all six markets (all $\delta_{bm} = 0$).",
      "tab:m1", "@{}lcccc@{}", " & " + " & ".join(BOOKS4), rows,
      note=("Product fixed effects. $^{*}$ $|t| \\geq 1.645$, $^{**}$ $|t| \\geq 1.96$. "
            f"$N = {thou(len(reg))}$, {thou(reg['product'].nunique())} products, {reg['Game_ID'].nunique()} games. "
            f"Joint test for all four books: $F = {F_all:.1f}$. Within $R^2$ is {within_r2:.3f}, against "
            f"{book_only_r2:.3f} without the market differences."))

CAL_NAMES = dict([("attempts", "Attempts"), ("completions", "Completions"), ("interceptions", "Interceptions"),
                  ("longest_completion", "Longest completion"), ("tds", "Touchdowns"), ("yds", "Passing yards")])
rows = [f"{CAL_NAMES[mk]} & {int(r.n)} & {r.implied:.3f} & {r.actual:.3f} & ${r.z:.2f}$" for mk, r in cal.iterrows()]
table("tab_cal", "Calibration of closing lines by market. Products is the number of products with a realized "
      "statistic, Implied the mean margin-free probability of the over, Actual the share of products in which the "
      "over won, and $z$ the test statistic for their difference.", "tab:cal", "@{}lrccc@{}",
      r"Market & Products & Implied & Actual & $z$", rows)

COND_NAMES = [("windy", "Windy (15+ mph, outdoors)"), ("cold", r"Cold (35$^\circ$F or less, outdoors)"),
              ("precip", "Rain or snow"), ("prime", "Prime time"), ("playoff", "Playoff"), ("dome", "Dome")]
rows = []
for v, lab in COND_NAMES:
    cells = " & ".join(f"${c:+.3f}{star(t)}$ \\scriptsize({t:.1f})" for c, t in (cond_res[v][b] for b in BOOKS4))
    rows.append(f"{lab} & {cond_games[v]} & {cells}")
table("tab_cond", r"Game conditions. Each cell is $\gamma_b$, how much the book's overround minus Caesars' on the "
      "same product changes in games with the condition, in percentage points, with $t$ statistics in small type. Games is the number of games with the condition.", "tab:cond",
      "@{}l r cccc@{}", "Condition & Games & " + " & ".join(BOOKS4), rows, size="footnotesize",
      extra=r"\setlength{\tabcolsep}{3pt}",
      note=r"$^{*}$ $|t| \geq 1.645$, $^{**}$ $|t| \geq 1.96$.")
print(f"Wrote {len(list(TAB.glob('*.tex')))} tables to {TAB}/")
