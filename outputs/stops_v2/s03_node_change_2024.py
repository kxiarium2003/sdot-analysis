"""s03 - 2024-04-01판 → 2024-09-03판 사이 NODE 변경 정밀 확인.

대상: stops_v1 s02_changed_ars.csv 의 (20240401→20240903, change에 NODE) 10건 [본건].
참고: s02(NODE 관점 ARS 집합 비교)에서 같은 구간에 더 잡힌 15건 = 2024 CSV의 ARS 중복(NODE 2개)이 20240903판에서 1개로 정리된 경우 [참고].
각 건: D21 이전/이후 NODE의 이름·좌표·있던 판본, D25(v7 parquet) 2024-07·08 일별 승차, D16 2024-01~2025-12 월별 기록(NODE·ARS·역명).
입력: stops_v1/s02_changed_ars.csv, s02_node_changes.csv, s02_node_by_version.parquet, s02_d16_pairs.parquet, s01_node_day.parquet
출력: s03_node_change_2024.csv
사용: python3 -I -B s03_node_change_2024.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *

v1 = pd.read_csv(V1 / "s02_changed_ars.csv", dtype=str)
v1 = v1[(v1.ver_a == "20240401") & (v1.ver_b == "20240903") & v1.change.str.contains("NODE", na=False)]
cases = [dict(group="본건(v1 10건)", ars=r.ars, node_before=r.node_a, node_after=r.node_b) for r in v1.itertuples()]
E = pd.read_csv(OUT / "s02_node_changes.csv", dtype=str)
e = E[(E.kind == "ARS의NODE변경") & (E.ver_a == "20240401") & (E.ver_b == "20240903") & ~E.ars_a.isin(v1.ars)]
for r in e.itertuples():
    old = [n for n in r.node_before.split(";") if n not in r.node_after.split(";")]
    cases.append(dict(group="참고(2024 CSV 중복 ARS 정리)", ars=r.ars_a, node_before=";".join(old), node_after=r.node_after))

NV = pd.read_parquet(OUT / "s02_node_by_version.parquet")
P16 = pd.read_parquet(OUT / "s02_d16_pairs.parquet")
ND = pd.read_parquet(OUT / "s01_node_day.parquet")
days24 = month_days("202407") + month_days("202408")


def d21(node, ver):
    r = NV[(NV.node == node) & (NV.ver == ver)]
    return r.iloc[0] if len(r) else None


def vers_of(node):
    v = sorted(NV.loc[NV.node == node, "ver"])
    return f"{v[0]}~{v[-1]}({len(v)})" if v else "없음"


def d16_months_str(mask):
    g = P16[mask].groupby("ym").agg(nodes=("node", lambda s: "/".join(sorted(set(s)))), ars=("ars", lambda s: "/".join(sorted(set(s.dropna())))),
                                    nm=("d16_nm_base", lambda s: "/".join(sorted(set(s.dropna())))), board=("board", "sum"))
    return " ; ".join(f"{ym}:{r.nodes}|{r.ars}|{r.nm}|{int(r.board)}" for ym, r in g.iterrows())


rows = []
for c in cases:
    ars, nb, na = c["ars"], c["node_before"], c["node_after"]
    b, a = d21(nb, "20240401"), d21(na, "20240903")
    d = dict(c, nm_before=b.stop_nm if b is not None else None, x_before=b.x if b is not None else None, y_before=b.y if b is not None else None,
             nm_after=a.stop_nm if a is not None else None, x_after=a.x if a is not None else None, y_after=a.y if a is not None else None,
             d21_vers_before=vers_of(nb), d21_vers_after=vers_of(na))
    if b is not None and a is not None:
        d["shift_m"] = float(hav(b.x, b.y, a.x, a.y))
    for lab, n in (("before", nb), ("after", na)):
        nd = ND[(ND.node == n) & (ND.board > 0)]
        for m in MS:
            x = nd[nd.ym == m]
            d[f"d25_{lab}_{m}_days"] = int((~x.imputed).sum())
            d[f"d25_{lab}_{m}_board"] = float(x.board.sum())
        x24 = nd[nd.date.isin(days24) & ~nd.imputed]
        d[f"d25_{lab}_first_2024"] = x24.date.min() if len(x24) else None
        d[f"d25_{lab}_last_2024"] = x24.date.max() if len(x24) else None
        d[f"d16_{lab}_node"] = d16_months_str(P16.node == n)
    d["d16_ars"] = d16_months_str(P16.ars == ars)
    # 일별 전환: 2024-07·08 에서 이전 NODE 마지막 활동일, 이후 NODE 첫 활동일
    ob, oa = d["d25_before_last_2024"], d["d25_after_first_2024"]
    tot_b = sum(d[f"d25_before_{m}_board"] for m in MS)
    if tot_b == 0 and oa is None:
        concl = "연구 기간 D25에 두 NODE 모두 승차 없음 → 연구 기간 정류장 아님"
    elif tot_b == 0 and oa == "20240701":
        concl = f"연구 기간 D25에는 이후 NODE({na})만 기록, 2024-07-01부터 → 이후 NODE·ARS·20240903판 좌표"
    elif tot_b == 0:
        concl = f"연구 기간 D25에는 이후 NODE({na})만 기록, 첫 활동 {oa}(그 전 2024 연구일엔 승차 없음) → 이후 NODE·ARS·20240903판 좌표, {oa} 신설로 봄"
    else:
        concl = f"이전 NODE도 연구 기간에 기록됨(마지막 {ob}) → 두 NODE를 따로 둠"
    d["conclusion"] = concl
    rows.append(d)
R = pd.DataFrame(rows)
R.to_csv(OUT / "s03_node_change_2024.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 200)
print(R[["group", "ars", "node_before", "node_after", "nm_before", "nm_after", "shift_m", "d21_vers_before", "d21_vers_after",
         "d25_after_first_2024", "d25_after_202407_days", "d25_after_202408_days"]].to_string(index=False))
for r in R[R.group.str.startswith("본건")].itertuples():
    print("\n", r.ars, r.node_before, "->", r.node_after, "|", r.conclusion)
    print("  D16 이전NODE:", r.d16_before_node[:400])
    print("  D16 이후NODE:", r.d16_after_node[:600])
    print("  D16 ARS:", r.d16_ars[:600])
