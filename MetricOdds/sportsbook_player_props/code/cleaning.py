"""
Cleaning rules shared by prop_overround_fe.py, part2_models.py and
data_appendix.py, so that every script applies exactly the same rules.

Requires: pandas, numpy
"""
import re

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2023-01-01")


# ---------------------------------------------------------------------------
# Play-by-play wall-clock times
# ---------------------------------------------------------------------------
def repair_play_times(pbp):
    """Return the repaired wall-clock time of every play and a report.

    A few plays carry a wrong time (one is stamped 22 hours late) and some have
    none. A time is repaired only if it is both far from the plays around it
    (more than 3 minutes from the median of the 7 surrounding plays) and out
    of order with its neighbours by more than a minute. Halftime and quarter
    breaks are long but in order, so the second condition leaves them alone;
    as an extra safeguard the first play of a period is never repaired.
    Repaired and missing times are replaced by that median.

    pbp must be in the file's play order, which is chronological within games.
    """
    raw = pd.to_datetime(pbp["Wall Clock"], utc=True, errors="coerce").dt.tz_localize(None)
    games = pbp["Game ID"]
    secs = (raw - EPOCH).dt.total_seconds()
    med = secs.groupby(games).transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
    prev = secs.groupby(games).transform(lambda s: s.ffill().shift(1))
    nxt = secs.groupby(games).transform(lambda s: s.bfill().shift(-1))

    out_of_order = ((secs - prev) < -60) | ((nxt - secs) < -60)
    far = (secs - med).abs() > 180
    period_start = pbp["Period"] != pbp.groupby("Game ID")["Period"].shift(1)
    missing = secs.isna()
    repaired = far & out_of_order & ~period_start & ~missing

    wall_clock = EPOCH + pd.to_timedelta(secs.where(~(missing | repaired), med), unit="s")
    report = pd.DataFrame({
        "missing": missing,
        "repaired": repaired,
        "far_in_order": far & ~out_of_order & ~missing,
        "period_start": period_start,
        "minutes_from_median": (secs - med) / 60,
        "raw": raw,
        "repaired_to": wall_clock,
    }, index=pbp.index)
    return wall_clock, report


# ---------------------------------------------------------------------------
# Bookmaker labels
# ---------------------------------------------------------------------------
# The Odds API's bookmaker key williamhill_us is Caesars Sportsbook. In the data
# it is labelled "William Hill (US)" until 3 October 2023 and "Caesars" from
# 6 October 2023, never both in the same game, and both labels price the same
# way (see tab_williamhill in data_appendix.py). Both are treated as Caesars.
BOOK_LABELS = {"William Hill (US)": "Caesars"}


def relabel_books(bookmaker):
    """Map every bookmaker label to the book it belongs to."""
    return bookmaker.replace(BOOK_LABELS)


# ---------------------------------------------------------------------------
# Running score
# ---------------------------------------------------------------------------
SCORE_COLS = ["Home Team Points", "Away Team Points"]


def fix_scores(pbp):
    """Return corrected running scores and a flag for each changed play.

    A team's score never falls during a game. A play whose score is above a
    later score, or below an earlier one, breaks that rule. In the data this
    happens only on scoring plays recorded with a partly updated score; the
    plays around them carry the right score. A flagged play's score is
    replaced by the median score of the five plays centred on it.
    """
    out = pbp[SCORE_COLS].copy()
    flagged = pd.Series(False, index=pbp.index)
    games = pbp["Game ID"]
    for col in SCORE_COLS:
        s = pbp[col].astype(float)
        later_min = s.groupby(games).transform(lambda x: x[::-1].cummin()[::-1])
        earlier_max = s.groupby(games).transform(lambda x: x.cummax())
        bad = (s > later_min) | (s < earlier_max)
        med5 = s.groupby(games).transform(lambda x: x.rolling(5, center=True, min_periods=1).median())
        out[col] = s.where(~bad, med5)
        flagged |= bad
    return out, flagged


# ---------------------------------------------------------------------------
# Names and pass plays
# ---------------------------------------------------------------------------
def short_name(full):
    """'Patrick Mahomes' -> 'P.Mahomes', the format used in play descriptions."""
    full = re.sub(r"\(.*?\)", "", full).replace(" II", "").strip()
    parts = full.split()
    return parts[0][0].upper() + "." + parts[-1].capitalize() if len(parts) > 1 else full


def normalise(name):
    """'P.MAHOMES' or 'P.Mahomes' -> 'P.Mahomes'."""
    first, last = name.split(".", 1)
    return first + "." + last.capitalize()


PASSER = re.compile(r"([A-Z][\w']*\.[\w'\-]+) pass")


def parse_completion(desc):
    """Passer, yards and touchdown flag for one completed pass, or None."""
    if not isinstance(desc, str):
        return None
    if "overturned." in desc:                  # keep only the final ruling
        desc = desc.split("overturned.", 1)[-1]
    if "No Play" in desc:                       # nullified by penalty
        return None
    m = PASSER.search(desc)
    if not m:
        return None
    complete = (" complete" in desc) and ("incomplete" not in desc)
    if not complete:
        return None
    # Most completions read "Gain of N yards". When a penalty, fumble or review
    # is on the same play the text reads "Catch made by X for N yards" instead.
    g = (re.search(r"Gain of (-?\d+) yards?", desc)
         or re.search(r"Catch made by .*? for (-?\d+) yards?", desc))
    yards = int(g.group(1)) if g else 0
    td = int("TOUCHDOWN" in desc and "FUMBLES" not in desc)
    return m.group(1), yards, td


def players_in_games(pbp):
    """Set of (game, 'F.Surname') pairs for every name in the play descriptions."""
    named = (pbp["Description"].fillna("").str.findall(r"\b([A-Z][\w']*\.[\w'\-]+)")
             .explode().dropna())
    return set(zip(pbp.loc[named.index, "Game ID"], named.map(normalise)))


def to_utc(eastern):
    """Market Update times are Eastern; convert to naive UTC like Timestamp."""
    return (eastern.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
            .dt.tz_convert("UTC").dt.tz_localize(None))
