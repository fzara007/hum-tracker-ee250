"""Evaluate the song library on your own takes, and suggest matching thresholds.

Two tests, both using only the saved takes in data/library (no audio needed):

  1. Known songs (leave-one-out): hide one take, match it against all the others.
     Does the right song come out on top, and is it accepted?
  2. Unknown songs: hide ALL takes of one song, then match each of its takes. The
     right answer is now "unknown"; anything accepted is a false match. This is what
     happens when you hum a song the library has never heard.

It then tries a grid of (DTW_MAX_COST, DTW_MIN_MARGIN) values and suggests the pair
that accepts the most correct matches while keeping false matches low. Results go
to data/library_report.txt as well.

    python tools/eval_library.py

Needs at least 2 songs with 2+ takes each (more is better).

AI disclosure: drafted with assistance from Claude (Anthropic); reviewed and
modified by the team.
"""
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server import config as C  # noqa: E402
from server.song_id import load_library, song_costs  # noqa: E402

warnings.filterwarnings("ignore")


def ranked(costs):
    r = sorted(((c, info["song_key"], info) for c, info in costs.values()), key=lambda t: t[0])
    best_cost, best_key, best_info = r[0]
    margin = r[1][0] - best_cost if len(r) > 1 else float("inf")
    return best_key, best_info, best_cost, margin


def main():
    takes = load_library()
    per_song = Counter(info["song_key"] for info, _ in takes)
    names = {info["song_key"]: f"{info['title']} - {info.get('artist', '?')}" for info, _ in takes}
    multi = [k for k, n in per_song.items() if n >= 2]
    lines = [f"Library: {len(takes)} takes of {len(per_song)} songs"]
    lines += [f"  {n} x {names[k]}" for k, n in per_song.most_common()]
    if len(multi) < 2:
        sys.exit("\n".join(lines) + "\n\nNeed at least 2 songs with 2+ takes each. Sing along to more songs first.")

    print("Running leave-one-out tests...", flush=True)
    known, unknown = [], []          # (true_key, predicted_key, cost, margin)
    for i, (info, contour) in enumerate(takes):
        if info["song_key"] in multi:
            others = [t for j, t in enumerate(takes) if j != i]
            k, _, c, m = ranked(song_costs(contour, others))
            known.append((info["song_key"], k, c, m))
        rest = [t for t in takes if t[0]["song_key"] != info["song_key"]]
        if len(set(t[0]["song_key"] for t in rest)) >= 1:
            k, _, c, m = ranked(song_costs(contour, rest))
            unknown.append((info["song_key"], k, c, m))

    top1 = sum(t == p for t, p, _, _ in known) / len(known)

    def score(max_cost, min_margin):
        acc = lambda c, m: c <= max_cost and m >= min_margin
        right = sum(1 for t, p, c, m in known if acc(c, m) and t == p) / len(known)
        wrong = (sum(1 for t, p, c, m in known if acc(c, m) and t != p)
                 + sum(1 for _, _, c, m in unknown if acc(c, m))) / (len(known) + len(unknown))
        return right, wrong

    cur_right, cur_wrong = score(C.DTW_MAX_COST, C.DTW_MIN_MARGIN)
    grid = [(mc, mm) for mc in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2] for mm in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]]
    # best = most correct matches while false matches stay <= 5% (else: fewest false matches)
    scored = [(mc, mm, *score(mc, mm)) for mc, mm in grid]
    ok = [s for s in scored if s[3] <= 0.05]
    # ties: prefer the stricter setting (bigger margin, smaller max cost) - safer on new data
    best = (max(ok, key=lambda s: (s[2], -s[3], s[1], -s[0])) if ok
            else min(scored, key=lambda s: (s[3], -s[2])))

    lines += [
        "",
        f"Known-song test ({len(known)} takes): correct song ranked first {top1:.0%} of the time",
        f"Current thresholds (DTW_MAX_COST={C.DTW_MAX_COST}, DTW_MIN_MARGIN={C.DTW_MIN_MARGIN}):",
        f"  correct matches accepted: {cur_right:.0%}    false matches accepted: {cur_wrong:.0%}",
        f"Suggested: DTW_MAX_COST={best[0]}  DTW_MIN_MARGIN={best[1]}",
        f"  correct matches accepted: {best[2]:.0%}    false matches accepted: {best[3]:.0%}",
        "",
        "Typical melody error (semitones): right song "
        f"{sorted(c for t, p, c, _ in known if t == p)[len(known) // 2] if any(t == p for t, p, _, _ in known) else float('nan'):.2f}"
        f", unknown song's closest {sorted(c for _, _, c, _ in unknown)[len(unknown) // 2]:.2f}",
    ]
    text = "\n".join(lines)
    print(text)
    (C.DATA_DIR / "library_report.txt").write_text(text + "\n")
    print("\nTo use the suggestion, put those two values in .env and restart the server.")


if __name__ == "__main__":
    main()
