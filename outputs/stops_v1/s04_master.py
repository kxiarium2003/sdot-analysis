"""s04 - 연구 기간 정류장 기준 목록.

기준 = 연구 기간 4개월(202407·202408·202507·202508) 중 한 번이라도 board > 0 인 정상 ARS (5자리 숫자, 00000 아님).
       비정상 ARS('0')는 제외하고 따로 보고.
판본 후보 = 완전판 18개 (100행 표본판 20240812 제외. s02에서 그 100개 ARS는 20240903판과 완전히 같음).
월별 표: (ars, ym) 마다, 그 ARS가 들어 있는 판본 중 그 달과 가장 가까운 판본 (거리 = 판본 날짜와 그 달 1일~말일 사이 일수, 달 안이면 0;
         같으면 달 중간과 가까운 쪽, 그래도 같으면 나중 판본).
정류장별 표: ars, node, stop_nm, x, y 는 2025-08과 가장 가까운(같은 규칙) 판본 기준.
  n_versions_present, name_variants(판본 날짜순 서로 다른 이름), study_name_variants(월별 표에서 고른 이름), node_variants, max_shift_m(전 완전판 간 최대 좌표 거리),
  study_shift_m(월별 표에서 고른 좌표들 간 최대 거리), months_with_board, flag.
판본 안 ARS 중복(2024 CSV 13개)은 s02와 같은 대표 행을 쓴다.
flag: 판본에없음 / 좌표50m초과_연구기간(study_shift_m) / 좌표50m초과_전판본·좌표500m초과_전판본(max_shift_m) /
      이름변경_연구기간(월별 표 이름이 다름) / 이름변경_전판본(공백·문장부호 무시해도 다름) / 이름표기만다름_전판본 /
      NODE변경 / 판본내ARS중복 / 먼판본사용_60일초과 / 해당월최근접판에없음
입력: s01_d21_long.parquet, s03_board_ars_month.parquet, data/raw/D23_stop_master/*.json (D21에 없는 ARS 참고 좌표)
출력: s04_ars_by_month.csv, s04_ars_master.csv
사용: python3 -I s04_master.py
"""
import sys, json, glob
from itertools import combinations
sys.path.insert(0, __import__("os").path.dirname(__file__))
from s00_common import *

L = load_long()
L = L[L.ars_ok & L.complete].copy()
L["dup"] = L.groupby(["ver", "ars"]).node.transform("nunique") > 1
dup_any = set(L.loc[L.dup, "ars"])
prefer = L[L.ver == "20240903"].set_index("ars").node.to_dict()
for v in sorted(L.ver.unique(), reverse=True):
    for a, n in L[L.ver == v].set_index("ars").node.items():
        prefer.setdefault(a, n)
P = one_per_ars(L, prefer)
VERS = sorted(P.ver.unique())

B = pd.read_parquet(OUT / "s03_board_ars_month.parquet")
B = B[B.board > 0]
B["ok"] = ars_valid(B.ars)
inval = B[~B.ok]
bm = B[B.ok].groupby(["ars", "ym"], as_index=False).board.sum()
base = sorted(bm.ars.unique())

# ---- 판본 선택 순위 (달별)
rank = {}
for ym in MS + ["202508"]:
    rank[ym] = sorted(VERS, key=lambda v: (gap_days(v, ym), mid_days(v, ym), -int(v)))
pres = P[P.ars.isin(base)].set_index(["ars", "ver"])
have = P[P.ars.isin(base)].groupby("ars").ver.apply(set).to_dict()


def pick(ars, ym):
    s = have.get(ars, set())
    for v in rank[ym]:
        if v in s:
            return v
    return None


rows = []
for r in bm.itertuples():
    v = pick(r.ars, r.ym)
    d = dict(ars=r.ars, ym=r.ym, board=r.board, ver=v, gap_days=gap_days(v, r.ym) if v else None, best_ver_for_month=rank[r.ym][0])
    if v:
        p = pres.loc[(r.ars, v)]
        d.update(node=p.node, stop_nm=p.stop_nm, x=p.x, y=p.y, stype=p.stype, dup_in_ver=bool(p.dup))
    rows.append(d)
M = pd.DataFrame(rows)
M["used_best_ver"] = M.ver == M.best_ver_for_month
M.to_csv(OUT / "s04_ars_by_month.csv", index=False, encoding="utf-8-sig")

# ---- 정류장별 표
rows = []
d23 = pd.DataFrame(sum((json.load(open(f))["tbisMasterStation"]["row"] for f in sorted(glob.glob(str(D23 / "tbisMasterStation_*.json")))), []))
d23 = d23.assign(ars=d23.CRTR_NO.astype(str)).drop_duplicates("ars").set_index("ars")
g_all = P[P.ars.isin(base)].sort_values("ver").groupby("ars")
mg = M.groupby("ars")
for ars in base:
    m = mg.get_group(ars)
    d = dict(ars=ars, months_with_board=";".join(sorted(m.ym)), board_4m=float(m.board.sum()))
    for ym in MS:
        d[f"board_{ym}"] = float(m.loc[m.ym == ym, "board"].sum())
    flags = []
    if ars in have:
        g = g_all.get_group(ars)
        v = pick(ars, "202508")
        p = pres.loc[(ars, v)]
        xy = g[["x", "y"]].drop_duplicates().to_numpy()
        mx = max((hav(a[0], a[1], b[0], b[1]) for a, b in combinations(xy, 2)), default=0.0)
        mxy = m[["x", "y"]].drop_duplicates().to_numpy()
        sx = max((hav(a[0], a[1], b[0], b[1]) for a, b in combinations(mxy, 2)), default=0.0)
        names = list(dict.fromkeys(g.stop_nm.fillna("")))
        nodes = list(dict.fromkeys(g.node))
        d.update(node=p.node, stop_nm=p.stop_nm, x=p.x, y=p.y, stype=p.stype, master_ver=v, master_gap_days=gap_days(v, "202508"),
                 n_versions_present=len(g), first_ver=g.ver.min(), last_ver=g.ver.max(),
                 name_variants=" | ".join(names), n_name_variants=len(names), n_name_variants_norm=name_norm(pd.Series(names)).nunique(),
                 node_variants=";".join(nodes), max_shift_m=round(float(mx), 2), study_shift_m=round(float(sx), 2),
                 month_vers=";".join(f"{a}:{b}" for a, b in zip(m.ym, m.ver)), max_month_gap_days=int(m.gap_days.max()))
        if sx > 50: flags.append("좌표50m초과_연구기간")
        if mx > 50: flags.append("좌표50m초과_전판본")
        if mx > 500: flags.append("좌표500m초과_전판본")
        nn = name_norm(pd.Series(names)).nunique()
        snm = list(dict.fromkeys(m.stop_nm.fillna("")))
        d.update(study_name_variants=" | ".join(snm))
        if len(snm) > 1: flags.append("이름변경_연구기간")
        if nn > 1: flags.append("이름변경_전판본")
        elif len(names) > 1: flags.append("이름표기만다름_전판본")
        if len(nodes) > 1: flags.append("NODE변경")
        if ars in dup_any: flags.append("판본내ARS중복")
        if m.gap_days.max() > 60: flags.append("먼판본사용_60일초과")
        if not m.used_best_ver.all(): flags.append("해당월최근접판에없음")
    else:
        flags.append("판본에없음")
        if ars in d23.index:
            r = d23.loc[ars]
            d.update(d23_node=str(r.CRTR_ID), d23_nm=r.CRTR_NM, d23_x=float(r.LOT), d23_y=float(r.LAT))
    d["flag"] = ";".join(flags)
    rows.append(d)
S = pd.DataFrame(rows)
S["board_share_pct_4m"] = 100 * S.board_4m / B.board.sum()
cols = ["ars", "node", "stop_nm", "x", "y", "stype", "master_ver", "master_gap_days", "n_versions_present", "first_ver", "last_ver",
        "name_variants", "n_name_variants", "n_name_variants_norm", "study_name_variants", "node_variants", "max_shift_m", "study_shift_m", "months_with_board",
        "month_vers", "max_month_gap_days", "flag", "board_4m", "board_share_pct_4m"] + [f"board_{m}" for m in MS] + ["d23_node", "d23_nm", "d23_x", "d23_y"]
S = S.reindex(columns=cols)
S.to_csv(OUT / "s04_ars_master.csv", index=False, encoding="utf-8-sig")

# ---- 요약 출력
print("기준 ARS", len(S), "/ 제외 비정상 ARS", inval.ars.unique().tolist(), "승차", inval.board.sum())
print("월별 표 행", len(M), "판본 사용:\n", M.groupby(["ym", "ver"]).size().to_string())
print("master_ver:\n", S.master_ver.value_counts(dropna=False).to_string())
fl = S.flag.str.split(";").explode()
fl = fl[fl != ""]
tb = B.board.sum()
out = []
for f in fl.unique():
    s = S[S.flag.str.contains(f, regex=False)]
    out.append((f, len(s), round(100 * s.board_4m.sum() / tb, 4)))
print(pd.DataFrame(out, columns=["flag", "n_ars", "board_share_pct_4m"]).to_string(index=False))
print("flag 없음", int((S.flag == "").sum()))
