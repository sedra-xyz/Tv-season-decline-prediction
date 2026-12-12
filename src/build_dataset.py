"""Build the season-level dataset (data/seasons.csv) from IMDb's non-commercial datasets.

Usage:
    python src/build_dataset.py --raw raw/ --out data/tv_seasons.csv

The --raw folder must contain these files from https://datasets.imdbws.com/ :
    title.basics.tsv.gz, title.episode.tsv.gz, title.ratings.tsv.gz,
    title.crew.tsv.gz, title.principals.tsv.gz

The raw files are large (about 1.2 GB together) and are not stored in the
repository. Only the derived season-level CSV is. IMDb updates the files daily,
so a rebuild on another date will give slightly different numbers.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SERIES_VOTES = 5000      # series must have at least this many IMDb votes
MIN_RATED_EPISODES = 4       # a season needs at least this many rated episodes
MIN_SEASONS = 3              # a series needs at least this many qualifying seasons
DECLINE_THRESHOLD = 0.2      # outcome: season average drops by at least this much
UNSCRIPTED = {"Talk-Show", "News", "Game-Show", "Reality-TV"}
MAIN_CAST_SHARE = 0.5        # "main cast" = credited in at least half of a season's episodes


def read_tsv(path, **kw):
    return pd.read_csv(path, sep="\t", na_values="\\N", quoting=3, dtype=str,
                       keep_default_na=False, **kw)


def main(raw: Path, out: Path):
    # ---------------------------------------------------------------- series
    print("reading title.basics ...")
    basics = read_tsv(raw / "title.basics.tsv.gz",
                      usecols=["tconst", "titleType", "primaryTitle", "startYear",
                               "runtimeMinutes", "genres"])
    ratings = read_tsv(raw / "title.ratings.tsv.gz")
    ratings["averageRating"] = ratings["averageRating"].astype(float)
    ratings["numVotes"] = ratings["numVotes"].astype(int)

    series = basics[basics["titleType"] == "tvSeries"].merge(ratings, on="tconst")
    series = series[series["numVotes"] >= MIN_SERIES_VOTES].copy()
    series["genres"] = series["genres"].fillna("")
    unscripted = series["genres"].str.split(",").apply(lambda g: bool(UNSCRIPTED & set(g)))
    series = series[~unscripted]
    print(f"  candidate scripted series with >= {MIN_SERIES_VOTES} votes: {len(series):,}")

    # -------------------------------------------------------------- episodes
    print("reading title.episode ...")
    ep = read_tsv(raw / "title.episode.tsv.gz")
    ep = ep[ep["parentTconst"].isin(series["tconst"])].dropna(subset=["seasonNumber"])
    ep["seasonNumber"] = pd.to_numeric(ep["seasonNumber"], errors="coerce")
    ep["episodeNumber"] = pd.to_numeric(ep["episodeNumber"], errors="coerce")
    ep = ep[ep["seasonNumber"] >= 1]

    ep_basics = basics[basics["tconst"].isin(ep["tconst"])][["tconst", "startYear", "runtimeMinutes"]]
    ep = ep.merge(ep_basics, on="tconst", how="left").merge(ratings, on="tconst", how="inner")
    ep["startYear"] = pd.to_numeric(ep["startYear"], errors="coerce")
    ep["runtimeMinutes"] = pd.to_numeric(ep["runtimeMinutes"], errors="coerce")
    del basics

    # keep seasons with enough rated episodes, then series with enough seasons
    n_eps = ep.groupby(["parentTconst", "seasonNumber"])["tconst"].transform("size")
    ep = ep[n_eps >= MIN_RATED_EPISODES]
    n_seasons = ep.groupby("parentTconst")["seasonNumber"].transform("nunique")
    ep = ep[n_seasons >= MIN_SEASONS].copy()
    ep["seasonNumber"] = ep["seasonNumber"].astype(int)
    ep = ep.sort_values(["parentTconst", "seasonNumber", "episodeNumber", "startYear", "tconst"])
    print(f"  rated episodes kept: {len(ep):,} from {ep['parentTconst'].nunique():,} series")
    ep_ids = set(ep["tconst"])

    # -------------------------------------------------------- crew & cast
    print("reading title.crew ...")
    crew = read_tsv(raw / "title.crew.tsv.gz")
    crew = crew[crew["tconst"].isin(ep_ids)]
    ep = ep.merge(crew, on="tconst", how="left")

    print("reading title.principals (large, chunked) ...")
    cast_parts = []
    for chunk in read_tsv(raw / "title.principals.tsv.gz",
                          usecols=["tconst", "nconst", "category"], chunksize=5_000_000):
        chunk = chunk[chunk["tconst"].isin(ep_ids) & chunk["category"].isin(["actor", "actress"])]
        cast_parts.append(chunk[["tconst", "nconst"]])
    cast = pd.concat(cast_parts)
    cast_by_ep = cast.groupby("tconst")["nconst"].apply(set)
    ep["cast"] = ep["tconst"].map(cast_by_ep)

    def to_set(x):
        return set(x.split(",")) if isinstance(x, str) and x else set()

    ep["writer_set"] = ep["writers"].apply(to_set)
    ep["director_set"] = ep["directors"].apply(to_set)
    ep["cast"] = ep["cast"].apply(lambda s: s if isinstance(s, set) else set())

    # ------------------------------------------------------ season summaries
    print("summarising seasons ...")
    sinfo = series.set_index("tconst")
    rows = []
    for sid, g in ep.groupby("parentTconst", sort=False):
        seasons = {}
        for s, sg in g.groupby("seasonNumber"):
            r = sg["averageRating"].to_numpy()
            k = min(3, len(r))
            writer_counts = pd.Series([w for ws in sg["writer_set"] for w in ws]).value_counts()
            cast_counts = pd.Series([c for cs in sg["cast"] for c in cs]).value_counts()
            seasons[s] = dict(
                avg=r.mean(), sd=r.std(ddof=1), trend=r[-k:].mean() - r[:k].mean(),
                finale_gap=r[-1] - r.mean(), n=len(r),
                votes=sg["numVotes"].mean(), runtime=sg["runtimeMinutes"].mean(),
                year=sg["startYear"].min(),
                writers=set(writer_counts.index), writer_counts=writer_counts,
                directors=set().union(*sg["director_set"]),
                ep_writer_sets=list(sg["writer_set"]),
                main_cast=set(cast_counts[cast_counts >= MAIN_CAST_SHARE * len(sg)].index),
                all_cast=set(cast_counts.index),
            )
        if 1 in seasons and len(seasons[1]["writer_counts"]):
            wc = seasons[1]["writer_counts"]
            head_writers = set(wc[wc == wc.max()].index[:3]) | set(wc.index[:2])
        else:
            head_writers = set()

        info = sinfo.loc[sid]
        genres = set(info["genres"].split(","))
        series_runtime = pd.to_numeric(info["runtimeMinutes"], errors="coerce")
        writers_so_far = set()
        nums = sorted(seasons)
        for i, s in enumerate(nums):
            cur = seasons[s]
            if i > 0 and s - 1 in seasons:
                prev = seasons[s - 1]
                pp = seasons.get(s - 2)
                rt_cur = cur["runtime"] if pd.notna(cur["runtime"]) else series_runtime
                rt_prev = prev["runtime"] if pd.notna(prev["runtime"]) else series_runtime
                credited = [ws for ws in cur["ep_writer_sets"] if ws]
                rows.append(dict(
                    series_id=sid, series_title=info["primaryTitle"], season_number=s,
                    season_year=cur["year"],
                    # outcome
                    avg_rating=cur["avg"], rating_change=cur["avg"] - prev["avg"],
                    decline=int(cur["avg"] - prev["avg"] <= -DECLINE_THRESHOLD),
                    # earlier reception
                    prev_avg_rating=prev["avg"], prev_rating_sd=prev["sd"],
                    prev_trend=prev["trend"], prev_finale_gap=prev["finale_gap"],
                    prev_rating_change=(prev["avg"] - pp["avg"]) if pp else np.nan,
                    # audience engagement
                    prev_log_votes=np.log1p(prev["votes"]),
                    prev_votes_change=(np.log1p(prev["votes"]) - np.log1p(pp["votes"])) if pp else np.nan,
                    # format and schedule
                    n_episodes=cur["n"], episodes_change=cur["n"] - prev["n"],
                    avg_runtime=rt_cur, runtime_change=rt_cur - rt_prev,
                    years_since_prev=cur["year"] - prev["year"],
                    series_start_year=pd.to_numeric(info["startYear"], errors="coerce"),
                    is_comedy=int("Comedy" in genres), is_drama=int("Drama" in genres),
                    is_animation=int("Animation" in genres),
                    # behind the scenes
                    writers_returning_share=(len(cur["writers"] & prev["writers"]) / len(cur["writers"])
                                             if cur["writers"] else np.nan),
                    new_writers=len(cur["writers"] - writers_so_far - prev["writers"]),
                    head_writer_share=(np.mean([bool(ws & head_writers) for ws in credited])
                                       if credited and head_writers else np.nan),
                    directors_returning_share=(len(cur["directors"] & prev["directors"]) / len(cur["directors"])
                                               if cur["directors"] else np.nan),
                    main_cast_lost=len(prev["main_cast"] - cur["all_cast"]),
                ))
            writers_so_far |= cur["writers"]

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["season_year"])
    df["season_year"] = df["season_year"].astype(int)
    df.insert(df.columns.get_loc("season_year") + 1, "split",
              np.where(df["season_year"] <= 2018, "train", "test"))
    df = df.sort_values(["series_id", "season_number"]).reset_index(drop=True)
    num = df.select_dtypes("float").columns
    df[num] = df[num].round(4)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} seasons from {df['series_id'].nunique():,} series to {out}")
    print(f"decline rate: {df['decline'].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=Path("raw"), help="folder with the IMDb .tsv.gz files")
    ap.add_argument("--out", type=Path, default=Path("data/tv_seasons.csv"))
    a = ap.parse_args()
    main(a.raw, a.out)
