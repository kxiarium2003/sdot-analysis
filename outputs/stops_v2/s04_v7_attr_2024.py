"""s04 - v7 ARS·이름·좌표 출처 점검 (2024년 두 달).

v7 속성(재구성, stops_v1 s05 B와 같음): NODE로 D21 20250801판 + 보정 2건(09642←20251117, 05229←20260902), 없으면 D23.
비교 대상: 그 NODE가 들어 있는 판본 중 그 달에 가장 가까운 판본(s00 ver_rank). 참고로 D16 서울시 버스 정류장별 시간대별 승하차 데이터
그 달 기록(NODE의 ARS·역명)과 v7 parquet 의 ars 도 붙임.
대상: 2024-07·08 D25(v7) board > 0 NODE.
입력: s01_node_activity.csv, s02_node_by_version.parquet, s02_d16_pairs.parquet, D23
출력: s04_v7_attr_2024.csv ((NODE, 월) 행), s04_summary.csv
사용: python3 -I -B s04_v7_attr_2024.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

A = pd.read_csv(OUT / "s01_node_activity.csv", dtype={"node": str, "ars": str, "ym": str})
NV = pd.read_parquet(OUT / "s02_node_by_version.parquet")
VERS = sorted(NV.ver.unique())
have = NV.groupby("node").ver.apply(set).to_dict()
NVi = NV.set_index(["node", "ver"])
P16 = pd.read_parquet(OUT / "s02_d16_pairs.parquet")
d23 = load_d23().drop_duplicates("CRTR_ID").set_index("CRTR_ID")

# v7 재구성
v7 = NV[NV.ver == "20250801"].set_index("node")[["ars", "stop_nm", "x", "y"]].copy()
v7["src"] = "D21_20250801"
for ars, ver in FIX.items():
    o = NV[(NV.ver == ver) & (NV.ars == ars)].iloc[0]
    v7.loc[v7.ars == ars, ["x", "y", "src"]] = [o.x, o.y, f"D21_20250801+보정({ver})"]

rows = []
for r in A[A.ym.isin(["202407", "202408"])].itertuples():
    d = dict(node=r.node, ym=r.ym, board=r.board_month, v7_parquet_ars=r.ars)
    v = first_present(have.get(r.node, set()), r.ym, VERS)
    if v:
        p = NVi.loc[(r.node, v)]
        d.update(near_ver=v, near_gap_days=gap_days(v, r.ym), near_ars=p.ars, near_nm=p.stop_nm, near_x=p.x, near_y=p.y)
    if r.node in v7.index:
        q = v7.loc[r.node]
        d.update(v7_src=q.src, v7_ars=q.ars, v7_nm=q.stop_nm, v7_x=q.x, v7_y=q.y)
    elif r.node in d23.index:
        q = d23.loc[r.node]
        d.update(v7_src="D23", v7_ars=q.CRTR_NO, v7_nm=q.CRTR_NM, v7_x=float(q.LOT), v7_y=float(q.LAT))
    p16 = P16[(P16.ym == r.ym) & (P16.node == r.node)]
    if len(p16):
        d.update(d16_ars=";".join(sorted(set(p16.ars.dropna()))), d16_nm=";".join(sorted(set(p16.d16_nm_base.dropna()))))
    rows.append(d)
R = pd.DataFrame(rows)
R["shift_m"] = hav(R.near_x, R.near_y, R.v7_x, R.v7_y)
R["ars_diff"] = R.near_ars.notna() & R.v7_ars.notna() & (R.near_ars != R.v7_ars)
R["nm_diff"] = R.near_nm.notna() & R.v7_nm.notna() & (R.near_nm != R.v7_nm)
R["nm_diff_norm"] = R.nm_diff & (name_norm(R.near_nm) != name_norm(R.v7_nm))
R["near_missing"] = R.near_ver.isna()
R["v7_not_20250801"] = R.v7_src != "D21_20250801"
R["d16_ars_eq_near"] = R.d16_ars.isna() | (R.d16_ars == R.near_ars)
R["d16_ars_eq_v7"] = R.d16_ars.isna() | (R.d16_ars == R.v7_ars)
R["parquet_ars_eq_v7"] = R.v7_parquet_ars == R.v7_ars
R.to_csv(OUT / "s04_v7_attr_2024.csv", index=False, encoding="utf-8-sig")

S = []
for ym, g in R.groupby("ym"):
    T = g.board.sum()
    for lab, m in [("활동 NODE", g.node.notna()), ("가장 가까운 판본=20240903", g.near_ver == "20240903"), ("가장 가까운 판본이 다른 판본", g.near_ver.notna() & (g.near_ver != "20240903")),
                   ("D21 어느 판본에도 없음", g.near_missing), ("v7 출처 D23", g.v7_src == "D23"), ("v7 출처 보정", g.v7_src.fillna("").str.contains("보정")),
                   ("ARS 다름", g.ars_diff), ("이름 다름", g.nm_diff), ("이름 다름(표기 차이 제외)", g.nm_diff_norm),
                   ("좌표 1m 초과", g.shift_m > 1), ("좌표 10m 초과", g.shift_m > 10), ("좌표 50m 초과", g.shift_m > 50), ("좌표 100m 초과", g.shift_m > 100),
                   ("ARS·이름·좌표(1m) 중 하나라도 다름", g.ars_diff | g.nm_diff | (g.shift_m > 1)),
                   ("D16 기록 없음", g.d16_ars.isna()), ("D16 ARS ≠ 가까운 판본 ARS", ~g.d16_ars_eq_near), ("D16 ARS ≠ v7 ARS", ~g.d16_ars_eq_v7),
                   ("parquet ars ≠ v7 재구성 ARS", ~g.parquet_ars_eq_v7)]:
        S.append(dict(ym=ym, item=lab, n_node=int(m.sum()), board=float(g.loc[m, "board"].sum()), board_share_pct=round(100 * g.loc[m, "board"].sum() / T, 4)))
S = pd.DataFrame(S)
S.to_csv(OUT / "s04_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(S.to_string(index=False))
print(R.near_ver.value_counts(dropna=False).to_dict())
print(R[~R.d16_ars_eq_near][["node", "ym", "near_ars", "v7_ars", "d16_ars", "near_nm", "d16_nm", "board"]].head(20).to_string(index=False))
