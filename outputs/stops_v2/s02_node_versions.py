"""s02 - D21 서울시 버스정류소 위치정보 완전판 18개를 NODE 키로 대조.

- s02_node_by_version.parquet: (ver, node)별 ARS·이름·좌표·정류소타입 + 연구 기간 활동 여부(s01).
- s02_node_study_summary.csv: 연구 기간 활동 NODE마다 판본 수, 빠진 판본, 인접(그 NODE가 있는 판본끼리) 사이 ARS·이름·좌표·타입 변경 전부.
- s02_node_changes.csv: 모든 NODE의 판본 사이 변경 사건(긴 표). 종류:
    NODE의ARS변경 / 이름변경 / 좌표이동(>1m) / 타입변경 / 처음등장 / 사라짐 / 재등장   (NODE 관점, 같은 NODE가 있는 앞뒤 판본 비교)
    ARS의NODE변경  (ARS 관점: 같은 ARS가 인접 완전판 둘 다에 있는데 NODE 집합이 다름. stops_v1 s02 의 13건)
  각 사건에 그 NODE가 D25(v7)에서 연구 기간에 활동했는지, 그 ARS가 D16 서울시 버스 정류장별 시간대별 승하차 데이터의
  연구 기간 4개월에 있었는지(승차 > 0) 붙임.
- s02_d16_pairs.parquet: D16 로컬 24개월(2024-01~2025-12)의 (월, NODE, ARS, 역명) 승차 합 (s03~s06 입력).
입력: stops_v1/s01_d21_long.parquet, s01_node_activity.csv, data/raw/D16_bus_hourly/*.csv
사용: python3 -I -B s02_node_versions.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

# ---- D16 쌍 (24개월)
parts = []
for ym in d16_months():
    d = load_d16(ym)
    g = d.groupby(["ym", "node", "ars", "d16_nm_base"], dropna=False).agg(board=("board", "sum"), alight=("alight", "sum"), routes=("route", "nunique")).reset_index()
    parts.append(g)
P16 = pd.concat(parts, ignore_index=True).astype({"node": "string", "ars": "string", "d16_nm_base": "string"})
P16.to_parquet(OUT / "s02_d16_pairs.parquet", index=False)
st16 = P16[P16.ym.isin(MS) & (P16.board > 0)]
ars_study16 = set(st16.ars.dropna())
node_study16 = set(st16.node.dropna())

A = pd.read_csv(OUT / "s01_node_activity.csv", dtype={"node": str, "ars": str, "ym": str})
act = set(A.node)
act_months = A.groupby("node").ym.apply(lambda s: ";".join(sorted(s))).to_dict()

L = load_d21()
L = L[["ver", "node", "ars", "stop_nm", "x", "y", "stype"]].copy()
for c in ["ver", "node", "ars", "stop_nm", "stype"]:
    L[c] = L[c].astype(object).where(L[c].notna(), None)
assert not L.duplicated(["ver", "node"]).any()
VERS = sorted(L.ver.unique())
L["active_study"] = L.node.isin(act)
L.to_parquet(OUT / "s02_node_by_version.parquet", index=False)

# ---- NODE 관점 사건
ev = []
G = L.sort_values("ver").groupby("node")
for node, g in G:
    g = g.reset_index(drop=True)
    vi = [VERS.index(v) for v in g.ver]
    ev.append(dict(node=node, kind="처음등장", ver_b=g.ver[0], ars_b=g.ars[0], nm_b=g.stop_nm[0]))
    for i in range(1, len(g)):
        a, b = g.iloc[i - 1], g.iloc[i]
        base = dict(node=node, ver_a=a.ver, ver_b=b.ver, ars_a=a.ars, ars_b=b.ars, nm_a=a.stop_nm, nm_b=b.stop_nm,
                    x_a=a.x, y_a=a.y, x_b=b.x, y_b=b.y, stype_a=a.stype, stype_b=b.stype)
        sh = float(hav(a.x, a.y, b.x, b.y))
        if vi[i] - vi[i - 1] > 1:
            ev.append(dict(base, kind="재등장", missing_vers=";".join(VERS[vi[i - 1] + 1:vi[i]]), shift_m=sh))
        if a.ars != b.ars:
            ev.append(dict(base, kind="NODE의ARS변경", shift_m=sh))
        if (a.stop_nm or "") != (b.stop_nm or ""):
            ev.append(dict(base, kind="이름변경", name_norm_same=name_norm(pd.Series([a.stop_nm])).iloc[0] == name_norm(pd.Series([b.stop_nm])).iloc[0], shift_m=sh))
        if sh > 1:
            ev.append(dict(base, kind="좌표이동", shift_m=sh))
        if (a.stype or "") != (b.stype or ""):
            ev.append(dict(base, kind="타입변경", shift_m=sh))
    if vi[-1] != len(VERS) - 1:
        z = g.iloc[-1]
        ev.append(dict(node=node, kind="사라짐", ver_a=z.ver, ver_b=VERS[vi[-1] + 1], ars_a=z.ars, nm_a=z.stop_nm, x_a=z.x, y_a=z.y))
# ---- ARS 관점: 인접 완전판 사이 ARS의 NODE 집합 변경
sets = L.groupby(["ver", "ars"]).node.apply(lambda s: frozenset(s)).to_dict()
for va, vb in zip(VERS[:-1], VERS[1:]):
    A_ = {a: n for (v, a), n in sets.items() if v == va}
    B_ = {a: n for (v, a), n in sets.items() if v == vb}
    for ars in set(A_) & set(B_):
        if A_[ars] != B_[ars]:
            na, nb = sorted(A_[ars]), sorted(B_[ars])
            ra = L[(L.ver == va) & (L.ars == ars)].sort_values("node").iloc[0]
            rb = L[(L.ver == vb) & (L.ars == ars)].sort_values("node").iloc[0]
            ev.append(dict(node=";".join(nb), kind="ARS의NODE변경", ver_a=va, ver_b=vb, ars_a=ars, ars_b=ars,
                           node_before=";".join(na), node_after=";".join(nb), nm_a=ra.stop_nm, nm_b=rb.stop_nm,
                           x_a=ra.x, y_a=ra.y, x_b=rb.x, y_b=rb.y, shift_m=float(hav(ra.x, ra.y, rb.x, rb.y))))
E = pd.DataFrame(ev)


def active_nodes(s):
    if pd.isna(s):
        return ""
    return ";".join(f"{n}:{act_months.get(n, '-')}" for n in str(s).split(";"))


E["node_active_study"] = E.node.map(lambda s: any(n in act for n in str(s).split(";")))
E["node_study_months"] = E.node.map(active_nodes)
for c in ["node_before", "node_after"]:
    if c in E:
        E[c + "_study_months"] = E[c].map(active_nodes)
E["ars_a_in_d16_study"] = E.ars_a.isin(ars_study16)
E["ars_b_in_d16_study"] = E.ars_b.isin(ars_study16)
E["in_study_window"] = E.ver_b.fillna("").between("20240701", "20250831") | E.ver_a.fillna("").between("20240701", "20250831")
order = ["kind", "node", "ver_a", "ver_b", "ars_a", "ars_b", "node_before", "node_after", "nm_a", "nm_b", "name_norm_same", "x_a", "y_a", "x_b", "y_b",
         "shift_m", "stype_a", "stype_b", "missing_vers", "node_active_study", "node_study_months", "node_before_study_months", "node_after_study_months",
         "ars_a_in_d16_study", "ars_b_in_d16_study", "in_study_window"]
E = E.reindex(columns=order)
E.to_csv(OUT / "s02_node_changes.csv", index=False, encoding="utf-8-sig")

# ---- 연구 기간 활동 NODE 요약
S = []
Ea = E[E.node_active_study & (E.kind != "ARS의NODE변경")]
eg = {k: g for k, g in Ea.groupby("node")}
for node in sorted(act):
    g = L[L.node == node].sort_values("ver")
    e = eg.get(node, pd.DataFrame(columns=E.columns))
    d = dict(node=node, study_months=act_months[node], n_versions=len(g), first_ver=g.ver.min() if len(g) else None, last_ver=g.ver.max() if len(g) else None)
    if len(g):
        vi = [VERS.index(v) for v in g.ver]
        d["missing_between"] = ";".join(v for v in VERS[vi[0]:vi[-1] + 1] if v not in set(g.ver))
        xy = g[["x", "y"]].drop_duplicates().to_numpy()
        d["max_pairwise_shift_m"] = float(max((hav(*xy[i], *xy[j]) for i in range(len(xy)) for j in range(i + 1, len(xy))), default=0.0))
        d["ars_variants"] = ";".join(dict.fromkeys(g.ars))
        d["name_variants"] = " | ".join(dict.fromkeys(g.stop_nm.fillna("")))
        d["stype_variants"] = ";".join(dict.fromkeys(g.stype.fillna("")))
    mv = e[e.kind == "좌표이동"]
    d.update(n_ars_change=int((e.kind == "NODE의ARS변경").sum()), ars_changes=";".join(f"{r.ver_b}:{r.ars_a}>{r.ars_b}" for r in e[e.kind == "NODE의ARS변경"].itertuples()),
             n_name_change=int((e.kind == "이름변경").sum()), n_name_change_norm=int(((e.kind == "이름변경") & (e.name_norm_same == False)).sum()),
             name_changes=" ; ".join(f"{r.ver_b}:{r.nm_a}>{r.nm_b}" for r in e[e.kind == "이름변경"].itertuples()),
             n_move_gt1=int((mv.shift_m > 1).sum()), n_move_gt10=int((mv.shift_m > 10).sum()), n_move_gt50=int((mv.shift_m > 50).sum()),
             n_move_gt100=int((mv.shift_m > 100).sum()), max_step_m=float(mv.shift_m.max()) if len(mv) else 0.0,
             moves=";".join(f"{r.ver_b}:{r.shift_m:.1f}m" for r in mv.itertuples()), n_stype_change=int((e.kind == "타입변경").sum()),
             n_reappear=int((e.kind == "재등장").sum()), in_d16_study=node in node_study16)
    S.append(d)
S = pd.DataFrame(S)
bm = A.groupby("node").board_month.sum()
S["board_4m"] = S.node.map(bm)
S.to_csv(OUT / "s02_node_study_summary.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("D16 월:", d16_months())
print("사건 수(전체):", E.kind.value_counts().to_dict())
print("사건 수(연구 기간 활동 NODE):", E[E.node_active_study].kind.value_counts().to_dict())
tb = bm.sum()
print("활동 NODE", len(S), "D21 판본 0개", int((S.n_versions == 0).sum()), "18개 모두", int((S.n_versions == 18).sum()))
print(S.n_versions.value_counts().sort_index().to_dict())
for col in ["n_ars_change", "n_name_change", "n_name_change_norm", "n_move_gt1", "n_move_gt10", "n_move_gt50", "n_move_gt100", "n_stype_change", "n_reappear"]:
    m = S[col] > 0
    print(col, int(m.sum()), round(100 * S.loc[m, "board_4m"].sum() / tb, 4))
print(E[E.kind == "ARS의NODE변경"][["ver_a", "ver_b", "ars_a", "node_before", "node_after", "nm_a", "nm_b", "shift_m", "node_before_study_months", "node_after_study_months", "ars_a_in_d16_study"]].to_string(index=False))
print(E[E.kind == "NODE의ARS변경"][["node", "ver_a", "ver_b", "ars_a", "ars_b", "nm_a", "nm_b", "node_study_months"]].to_string(index=False))
