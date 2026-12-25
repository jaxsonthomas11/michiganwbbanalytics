"""Step 1: turn play-by-play into stints.

A stint is a stretch of game time where the same 10 players are on the floor.
We start each game with the box score's starters, walk through the plays in
order, and swap players whenever a substitution is logged. While a lineup is on
the floor we count each side's points, possessions and seconds.

Every possession goes to the ten players on the floor for its last live play.
That matters for free throws: coaches often sub between free throws, and the
points belong to the lineup that drew the foul, not the one that just came in.

Output: data/stints_raw.parquet, data/quality.parquet, data/poss_stint.parquet
"""
import re, sys
import numpy as np, pandas as pd

COLS = ["game_id","season","season_type","game_date","game_play_number","period_number","start_game_seconds_remaining",
        "clock_minutes","clock_seconds","type_text","text","team_id","athlete_id_1","home_team_id","away_team_id",
        "home_score","away_score","possession_number","offense_team_id","is_substitution",
        "sub_in_player_id","sub_out_player_id","is_garbage_time"]

NOT_LIVE = {"MadeFreeThrow","Defensive Rebound","Dead Ball Rebound","ShortTimeOut","RegularTimeOut","OfficialTVTimeOut",
            "End Period","End Game","Substitution"}

def secs_left_in_period(m, s): return float(m) * 60 + float(s)

def build_game(g, starters):
    h, a = int(g.home_team_id.iloc[0]), int(g.away_team_id.iloc[0])
    floor = {h: set(starters.get(h, ())), a: set(starters.get(a, ()))}
    if len(floor[h]) != 5 or len(floor[a]) != 5: return [], dict(bad="starters")
    out, acts, off_floor, sec = [], 0, 0, {}
    poss = {}      # possession number -> [offense team, stint index, points]
    cur = None; hs = as_ = 0; last_poss = None; period = 1; clock = 600.0
    def new(): return dict(sec=0.0, pts_h=0, pts_a=0, poss_h=0, poss_a=0, garbage=0, live=0)
    cur = new()
    def close():
        nonlocal cur
        if cur["sec"] > 0 or cur["live"] > 0 or cur["pts_h"] + cur["pts_a"] > 0:
            cur.update(home=tuple(sorted(floor[h])), away=tuple(sorted(floor[a])), period=period,
                       ok=len(floor[h]) == 5 and len(floor[a]) == 5)
            out.append(cur)
        cur = new()
    for r in g.itertuples(index=False):
        if r.period_number != period:                    # new quarter: use up the old clock
            tick(floor, sec, cur, clock) ; close()
            period = r.period_number; clock = 600.0 if period <= 4 else 300.0
        now = secs_left_in_period(r.clock_minutes, r.clock_seconds)
        if now == now and now < clock:
            tick(floor, sec, cur, clock - now); clock = now
        if r.is_substitution:
            # close only if something happened since the last swap, so a batch of subs is one change
            if cur["sec"] > 0 or cur["live"] > 0 or cur["pts_h"] + cur["pts_a"] > 0: close()
            t = r.team_id
            if t in floor:
                if r.sub_out_player_id == r.sub_out_player_id: floor[t].discard(int(r.sub_out_player_id))
                if r.sub_in_player_id == r.sub_in_player_id: floor[t].add(int(r.sub_in_player_id))
            continue
        dh, da = max(0, r.home_score - hs), max(0, r.away_score - as_)
        if dh or da:
            hs = max(hs, r.home_score); as_ = max(as_, r.away_score)
        k = r.possession_number
        if k == k and r.offense_team_id == r.offense_team_id:
            e = poss.setdefault(k, [int(r.offense_team_id), len(out), 0, 0])
            if r.type_text not in NOT_LIVE: e[1] = len(out)
            e[2] += dh; e[3] += da
            cur["live"] += 1
        elif dh or da: cur["pts_h"] += dh; cur["pts_a"] += da
        if r.is_garbage_time is True: cur["garbage"] += 1
        # sanity check: is the player who just did something actually on our floor list?
        if r.team_id in floor and r.athlete_id_1 == r.athlete_id_1 and r.type_text not in ("Technical Foul",):
            acts += 1; off_floor += int(r.athlete_id_1) not in floor[r.team_id]
    tick(floor, sec, cur, clock); close()
    for k, (t, i, ph, pa) in poss.items():
        i = min(i, len(out) - 1); o = out[i]
        o["poss_h" if t == h else "poss_a"] += 1; o["pts_h"] += ph; o["pts_a"] += pa
    return out, dict(bad="", pmap=[(k, v[0], min(v[1], len(out)-1)) for k, v in poss.items()], acts=acts, off_floor=off_floor, sec=sec, fh=hs, fa=as_)

def tick(floor, sec, cur, dt):
    cur["sec"] += dt
    for t in floor.values():
        for p in t: sec[p] = sec.get(p, 0) + dt

if __name__ == "__main__":
    S, Q, M, P = [], [], [], []
    for yr in (2025, 2026, 2027):
        p = pd.read_parquet(f"data/play_by_play_{yr}.parquet", columns=COLS)
        have = p.loc[p.is_substitution.fillna(False), "game_id"].unique()
        p = p[p.game_id.isin(have)].sort_values(["game_id","game_play_number"], kind="stable")
        p["is_substitution"] = p.is_substitution.fillna(False).astype(bool)
        b = pd.read_parquet(f"data/player_box_{yr}.parquet")
        b = b[b.game_id.isin(have)]
        st = b[b.starter.fillna(False).astype(bool)].groupby(["game_id","team_id"]).athlete_id.apply(lambda x: [int(v) for v in x])
        stx = {}
        for (gid, t), v in st.items(): stx.setdefault(gid, {})[int(t)] = v
        for gid, g in p.groupby("game_id", sort=False):
            stints, q = build_game(g, stx.get(gid, {}))
            r = g.iloc[0]
            meta = dict(game_id=gid, season=yr, date=r.game_date, home_id=int(r.home_team_id), away_id=int(r.away_team_id))
            for i, s in enumerate(stints): S.append({**meta, "stint": i, **s})
            for k, t, i in q.pop("pmap", []): P.append((gid, k, t, i))
            for pid, sec in q.pop("sec", {}).items(): M.append((gid, pid, sec / 60))
            Q.append({**meta, "n": len(stints), "ok_share": np.average([s["ok"] for s in stints], weights=[s["sec"]+1e-9 for s in stints]) if stints else 0, **q})
        print(yr, "games", len(have), "stints so far", len(S), flush=True)
    S, Q = pd.DataFrame(S), pd.DataFrame(Q)
    S.to_parquet("data/stints_raw.parquet"); Q.to_parquet("data/quality.parquet")
    pd.DataFrame(P, columns=["game_id","possession_number","off_id","stint"]).to_parquet("data/poss_stint.parquet")
    pd.DataFrame(M, columns=["game_id","athlete_id","calc_min"]).to_parquet("data/calc_minutes.parquet")
