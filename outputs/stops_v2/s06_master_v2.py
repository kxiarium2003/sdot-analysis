"""s06 - 정류장 기준 목록 2판 (NODE 키).

기준: 연구 기간(202407·202408·202507·202508) D25(v7 parquet) board > 0 NODE. 단 v7 ars '0' NODE 5개(가상정류장)는 제외하고 수·승차 기록.
(NODE, 월): 그 NODE가 있는 D21 완전판 중 그 달에 가장 가까운 판본(stops_v1과 같은 규칙)의 ARS·이름·좌표. 어느 판본에도 없으면 D23.
좌표 보정: ARS 09642 → 20251117판 좌표, ARS 05229 → 20260902판 좌표 (v7과 같음). coord_fix 열.
행정동: 2024년 달 bnd_oa_11_2024_2Q, 2025년 달 bnd_oa_11_2025_2Q (ADM_CD 8자리), 이름은 SGIS 2024 이름표(2025 경계 코드도 같은지 확인).
v7 비교: v7 parquet (NODE, 월) dong8. 좌표 차이는 v7 재구성 좌표(20250801판+보정, 없으면 D23)와의 거리.
입력: s01_node_activity.csv, s01_node_day.parquet, s02_node_by_version.parquet, D23, D9, in_sgis2024
출력: s06_node_by_month.csv, s06_node_master.csv, s06_dong_diff_v7.csv, s06_summary.csv
사용: python3 -I -B s06_master_v2.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

A = pd.read_csv(OUT / "s01_node_activity.csv", dtype={"node": str, "ars": str, "ym": str, "dong8": str})
ND = pd.read_parquet(OUT / "s01_node_day.parquet")
v7d = ND[ND.board > 0].groupby(["node", "ym"]).dong8.agg(lambda s: ";".join(sorted(set(s.dropna())))).rename("v7_dong8").reset_index()
NV = pd.read_parquet(OUT / "s02_node_by_version.parquet")
VERS = sorted(NV.ver.unique())
have = NV.groupby("node").ver.apply(set).to_dict()
NVi = NV.set_index(["node", "ver"])
d23 = load_d23().drop_duplicates("CRTR_ID").set_index("CRTR_ID")
DN = dong_names()
codes = {y: set(g.ADM_CD.astype(str)) for y, g in dong_layers().items()}
code_check = {y: (len(c), c == set(DN.index)) for y, c in codes.items()}

ex = A[A.node.isin(ARS0_NODES)]
base = A[~A.node.isin(ARS0_NODES)].copy()
total_board = A.groupby("ym").board_month.sum()

# 보정 좌표
fixxy = {}
for ars, ver in FIX.items():
    o = NV[(NV.ver == ver) & (NV.ars == ars)].iloc[0]
    fixxy[ars] = (o.x, o.y, ver, o.node)

rows = []
for r in base.itertuples():
    v = first_present(have.get(r.node, set()), r.ym, VERS)
    d = dict(node=r.node, ym=r.ym, board=r.board_month, midmonth=r.midmonth, active_imputed_only=r.active_imputed_only)
    if v:
        p = NVi.loc[(r.node, v)]
        d.update(src=f"D21_{v}", ver=v, gap_days=gap_days(v, r.ym), ars=p.ars, stop_nm=p.stop_nm, stype=p.stype, x=p.x, y=p.y)
    else:
        q = d23.loc[r.node]
        d.update(src="D23", ver=None, gap_days=None, ars=q.CRTR_NO, stop_nm=q.CRTR_NM, stype=q.CRTR_TYPE, x=float(q.LOT), y=float(q.LAT))
    d["coord_fix"] = ""
    if d["ars"] in fixxy:
        fx, fy, fv, fn = fixxy[d["ars"]]
        assert fn == r.node
        d["x_orig"], d["y_orig"] = d["x"], d["y"]
        d["x"], d["y"] = fx, fy
        d["coord_fix"] = f"ARS {d['ars']} 좌표를 D21 {fv}판으로 보정 (원래 {d['src']}, {hav(d['x_orig'], d['y_orig'], fx, fy):.0f}m 이동)"
    rows.append(d)
M = pd.DataFrame(rows)
M["dong8"] = pd.Series(pd.NA, index=M.index, dtype="string")
for y in ["2024", "2025"]:
    i = M.ym.str[:4] == y
    M.loc[i, "dong8"] = to_dong(M.loc[i, "x"], M.loc[i, "y"], y)
M["gu_nm"] = M.dong8.map(DN.gu_nm)
M["dong_nm"] = M.dong8.map(DN.dong_nm)
M = M.merge(v7d, on=["node", "ym"], how="left")

# v7 재구성 좌표
v7 = NV[NV.ver == "20250801"].set_index("node")[["x", "y"]].copy()
v7["v7_src"] = "D21_20250801"
for ars, (fx, fy, fv, fn) in fixxy.items():
    v7.loc[fn, ["x", "y", "v7_src"]] = [fx, fy, f"D21_20250801+보정({fv})"]
M["v7_src"] = M.node.map(v7.v7_src)
M["v7_x"] = M.node.map(v7.x)
M["v7_y"] = M.node.map(v7.y)
m23 = M.v7_src.isna()
M.loc[m23, "v7_src"] = "D23"
M.loc[m23, "v7_x"] = M.loc[m23, "node"].map(d23.LOT.astype(float))
M.loc[m23, "v7_y"] = M.loc[m23, "node"].map(d23.LAT.astype(float))
M["shift_vs_v7_m"] = hav(M.x, M.y, M.v7_x, M.v7_y)
M["dong_diff_v7"] = M.dong8.fillna("NA") != M.v7_dong8.fillna("NA")
M["v7_gu_nm"] = M.v7_dong8.map(DN.gu_nm)
M["v7_dong_nm"] = M.v7_dong8.map(DN.dong_nm)
M["board_share_pct_month"] = 100 * M.board / M.ym.map(total_board)
cols = ["node", "ym", "board", "board_share_pct_month", "src", "ver", "gap_days", "ars", "stop_nm", "stype", "x", "y", "coord_fix", "x_orig", "y_orig",
        "dong8", "gu_nm", "dong_nm", "v7_dong8", "v7_gu_nm", "v7_dong_nm", "dong_diff_v7", "v7_src", "v7_x", "v7_y", "shift_vs_v7_m", "midmonth", "active_imputed_only"]
M = M[cols]
M.to_csv(OUT / "s06_node_by_month.csv", index=False, encoding="utf-8-sig")

# ---- v7 대비 행정동 차이
D = M[M.dong_diff_v7].copy()


def cause(r):
    if r.src == "D23" and r.v7_src == "D23":
        return "같은 D23 좌표인데 동 다름"
    if r.shift_vs_v7_m <= 1:
        return "좌표 같음(1m 이하)인데 동 다름: 경계 판본 차이"
    if r.ym[:4] == "2024" and r.ver and r.ver != "20250801" and r.v7_src == "D21_20250801":
        return f"2024년 달 판본 차이: s06 {r.ver}판 vs v7 20250801판 좌표 {r.shift_vs_v7_m:.1f}m (행정동 경계 근처)"
    return f"좌표 출처 차이: s06 {r.src} vs v7 {r.v7_src}, {r.shift_vs_v7_m:.1f}m"


D["cause"] = D.apply(cause, axis=1) if len(D) else []
D = D[["ym", "node", "ars", "stop_nm", "board", "board_share_pct_month", "v7_dong8", "v7_gu_nm", "v7_dong_nm", "dong8", "gu_nm", "dong_nm",
       "shift_vs_v7_m", "src", "v7_src", "cause"]].rename(columns={"v7_dong8": "dong8_before_v7", "v7_gu_nm": "gu_before", "v7_dong_nm": "dong_before",
                                                              "dong8": "dong8_new", "gu_nm": "gu_new", "dong_nm": "dong_new"})
D.sort_values(["ym", "board"], ascending=[True, False]).to_csv(OUT / "s06_dong_diff_v7.csv", index=False, encoding="utf-8-sig")

# ---- NODE 표
S = []
for node, g in M.groupby("node"):
    g = g.sort_values("ym")
    v = first_present(have.get(node, set()), "202508", VERS)
    if v:
        p = NVi.loc[(node, v)]
        d = dict(node=node, ars=p.ars, stop_nm=p.stop_nm, stype=p.stype, x=p.x, y=p.y, src=f"D21_{v}")
    else:
        q = d23.loc[node]
        d = dict(node=node, ars=q.CRTR_NO, stop_nm=q.CRTR_NM, stype=q.CRTR_TYPE, x=float(q.LOT), y=float(q.LAT), src="D23")
    if d["ars"] in fixxy:
        d["x"], d["y"] = fixxy[d["ars"]][:2]
        d["coord_fix"] = f"D21 {fixxy[d['ars']][2]}판 좌표"
    xy = g[["x", "y"]].drop_duplicates().to_numpy()
    d.update(months_with_board=";".join(g.ym), n_months=len(g), board_4m=float(g.board.sum()),
             n_versions=len(have.get(node, set())), study_ars_variants=";".join(dict.fromkeys(g.ars)),
             study_name_variants=" | ".join(dict.fromkeys(g.stop_nm.fillna(""))),
             study_shift_m=float(max((hav(*xy[i], *xy[j]) for i in range(len(xy)) for j in range(i + 1, len(xy))), default=0.0)),
             month_src=";".join(f"{a}:{b}" for a, b in zip(g.ym, g.src)),
             dong8_by_month=";".join(f"{a}:{b}" for a, b in zip(g.ym, g.dong8.fillna("NA"))),
             dong_changes_in_study=g.dong8.fillna("NA").nunique() > 1,
             dong_nm_latest=f"{g.gu_nm.iloc[-1]} {g.dong_nm.iloc[-1]}", dong8_latest=g.dong8.iloc[-1],
             v7_dong_diff_months=";".join(g.loc[g.dong_diff_v7, "ym"]),
             midmonth=";".join(f"{a}:{b}" for a, b in zip(g.ym, g.midmonth.fillna("")) if b))
    fl = []
    if d["src"] == "D23": fl.append("D21에없음_D23사용")
    if d.get("coord_fix"): fl.append("좌표보정")
    if len(set(g.ars)) > 1: fl.append("연구기간ARS변경")
    if d["study_shift_m"] > 50: fl.append("연구기간좌표50m초과")
    if g.stop_nm.nunique() > 1: fl.append("연구기간이름변경")
    if d["dong_changes_in_study"]: fl.append("연구기간행정동변경")
    if d["v7_dong_diff_months"]: fl.append("v7과행정동다름")
    if any("강" in str(x) for x in g.midmonth.fillna("")): fl.append("달중간신설폐지_강")
    if pd.isna(d["dong8_latest"]): fl.append("행정동없음")
    d["flag"] = ";".join(fl)
    S.append(d)
S = pd.DataFrame(S)
S["board_share_pct_4m"] = 100 * S.board_4m / total_board.sum()
S.to_csv(OUT / "s06_node_master.csv", index=False, encoding="utf-8-sig")

# ---- 요약
sm = [dict(item="경계 코드 수·이름표 일치", value=str(code_check)),
      dict(item="활동 NODE(ars 0 포함)", value=A.node.nunique()),
      dict(item="제외 ars 0 NODE", value=ex.node.nunique()), dict(item="제외 ars 0 승차(4개월)", value=float(ex.board_month.sum())),
      dict(item="제외 ars 0 승차 비중 %", value=100 * ex.board_month.sum() / total_board.sum()),
      dict(item="기준 NODE", value=S.node.nunique()), dict(item="(NODE, 월) 행", value=len(M)),
      dict(item="고유 ARS (기준 NODE)", value=S.ars.nunique()), dict(item="ARS 하나에 NODE 여럿", value=int((S.groupby("ars").node.nunique() > 1).sum())),
      dict(item="행정동 없음 (NODE, 월)", value=int(M.dong8.isna().sum()))]
for ym in MS:
    g = M[M.ym == ym]
    sm.append(dict(item=f"{ym} 출처", value=g.src.value_counts().to_dict()))
    dd = g[g.dong_diff_v7]
    sm.append(dict(item=f"{ym} v7과 행정동 다름 NODE", value=len(dd)))
    sm.append(dict(item=f"{ym} v7과 행정동 다름 승차 비중 %", value=round(100 * dd.board.sum() / total_board[ym], 4)))
fl = S.flag.str.split(";").explode()
for f, n in fl[fl != ""].value_counts().items():
    sm.append(dict(item=f"flag {f}", value=f"{n}개, 승차 {S.loc[S.flag.str.contains(f), 'board_share_pct_4m'].sum():.4f}%"))
SM = pd.DataFrame(sm)
SM.to_csv(OUT / "s06_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
print(SM.to_string(index=False))
print(D.to_string(index=False))
print(S[S.flag.str.contains("연구기간행정동변경")][["node", "ars", "stop_nm", "dong8_by_month", "study_shift_m", "board_4m"]].to_string(index=False))
