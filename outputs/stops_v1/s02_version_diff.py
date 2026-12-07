"""s02 - D21 판본 간 비교 (ARS 기준).

비교쌍: 완전판 18개를 날짜순으로 인접한 17쌍 + v7 계열에서 쓴 20240903판 vs 20250801판
       + (참고) 100행 표본판 20240812 vs 20240903 (20240812에 있는 ARS만)
지표: ARS 추가·삭제, 같은 ARS의 이름 변경(원문 / 공백·문장부호 무시), NODE 변경, 좌표 이동 거리(하버사인, m)
판본 안 ARS 중복(2024 CSV에만 13개)은 20240903판과 같은 NODE 행을 대표로 쓴다(없으면 NODE 가장 작은 행). dup 열로 표시.
입력: s01_d21_long.parquet
출력: s02_version_diff.csv, s02_changed_ars.csv
사용: python3 -I s02_version_diff.py
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from s00_common import *

L = load_long()
L = L[L.ars_ok]
dupset = L.groupby(["ver", "ars"]).node.transform("nunique") > 1
L["dup"] = dupset
prefer = L[L.ver == "20240903"].set_index("ars").node.to_dict()
for v in sorted(L.ver.unique(), reverse=True):  # 20240903판에 없는 ARS는 최신 판본 NODE를 우선
    for a, n in L[L.ver == v].set_index("ars").node.items():
        prefer.setdefault(a, n)
P = one_per_ars(L, prefer).set_index(["ver", "ars"])

vers = sorted(L.loc[L.complete, "ver"].unique())
pairs = [(a, b, "인접") for a, b in zip(vers[:-1], vers[1:])] + [("20240903", "20250801", "v7계열")] + [("20240812", "20240903", "표본판(참고)")]


def compare(va, vb, kind):
    A, B = P.loc[va], P.loc[vb]
    if kind.startswith("표본판"):
        B = B[B.index.isin(A.index)]
    com = A.index.intersection(B.index)
    a, b = A.loc[com], B.loc[com]
    sh = pd.Series(hav(a.x, a.y, b.x, b.y), index=com)
    nm = a.stop_nm.fillna("") != b.stop_nm.fillna("")
    nmn = name_norm(a.stop_nm) != name_norm(b.stop_nm)
    nd = a.node != b.node
    s = dict(ver_a=va, ver_b=vb, kind=kind, days=(pd.Timestamp(vb) - pd.Timestamp(va)).days, ars_a=len(A), ars_b=len(B), common=len(com),
             added=int((~B.index.isin(A.index)).sum()), removed=int((~A.index.isin(B.index)).sum()),
             name_changed=int(nm.sum()), name_changed_ignoring_space_punct=int(nmn.sum()), node_changed=int(nd.sum()),
             shift_gt0=int((sh > 0.01).sum()), shift_gt1m=int((sh > 1).sum()), shift_gt10m=int((sh > 10).sum()), shift_gt50m=int((sh > 50).sum()),
             shift_gt100m=int((sh > 100).sum()), shift_gt500m=int((sh > 500).sum()), shift_gt1km=int((sh > 1000).sum()),
             shift_median_of_gt1m=float(sh[sh > 1].median()) if (sh > 1).any() else 0.0, shift_max_m=float(sh.max()),
             shift_max_ars=sh.idxmax() if len(sh) else "", dup_ars_a=int(A.dup.sum()), dup_ars_b=int(B.dup.sum()))
    det = []
    ch = pd.DataFrame({"name": nm, "node": nd, "xy": sh > 1})
    for ars, r in ch[ch.any(axis=1)].iterrows():
        t = [k for k, lab in (("name", "이름"), ("node", "NODE"), ("xy", "좌표")) if r[k]]
        det.append((ars, ";".join({"name": "이름", "node": "NODE", "xy": "좌표"}[k] for k in t)))
    rows = []
    for ars, c in det:
        ra, rb = a.loc[ars], b.loc[ars]
        rows.append(dict(ars=ars, change=c, nm_a=ra.stop_nm, nm_b=rb.stop_nm, node_a=ra.node, node_b=rb.node,
                         x_a=ra.x, y_a=ra.y, x_b=rb.x, y_b=rb.y, shift_m=round(float(sh[ars]), 2), stype_a=ra.stype, stype_b=rb.stype,
                         dup_a=bool(ra.dup), dup_b=bool(rb.dup)))
    for ars in B.index[~B.index.isin(A.index)]:
        r = B.loc[ars]
        rows.append(dict(ars=ars, change="추가", nm_b=r.stop_nm, node_b=r.node, x_b=r.x, y_b=r.y, stype_b=r.stype, dup_b=bool(r.dup)))
    if not kind.startswith("표본판"):
        for ars in A.index[~A.index.isin(B.index)]:
            r = A.loc[ars]
            rows.append(dict(ars=ars, change="삭제", nm_a=r.stop_nm, node_a=r.node, x_a=r.x, y_a=r.y, stype_a=r.stype, dup_a=bool(r.dup)))
    d = pd.DataFrame(rows)
    if len(d):
        d.insert(0, "kind", kind); d.insert(0, "ver_b", vb); d.insert(0, "ver_a", va)
    return s, d


S, D = [], []
for va, vb, k in pairs:
    s, d = compare(va, vb, k)
    S.append(s); D.append(d)
S = pd.DataFrame(S)
S.to_csv(OUT / "s02_version_diff.csv", index=False, encoding="utf-8-sig")
D = pd.concat(D, ignore_index=True)
D.to_csv(OUT / "s02_changed_ars.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(S.drop(columns=["shift_gt0", "dup_ars_a", "dup_ars_b"]).to_string(index=False))
print("상세 행", len(D), D.groupby("kind").change.value_counts().to_string())
