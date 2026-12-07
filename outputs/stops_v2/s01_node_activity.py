"""s01 - D25 서울시 정류장/역사별 수단 출발지/도착지 정보(v7 parquet board) 기준 124일 NODE 활동.

- 날짜 × NODE 승차 합. 124일 중 4일(20240820·21, 20250701·02)은 v4b가 D16 월합에서 채운 값(imputed)이라
  NODE 활동(첫·마지막 활동일, 연속 무승차)은 D25 실측 120일로만 계산한다. 보간일 활동은 따로 센다.
- 달 중간 신설·폐지 후보: 그 달 실측일 중 첫 활동일이 그 달 첫 실측일보다 늦음(lead_gap>0) / 마지막 활동일이 마지막 실측일보다 이름(tail_gap>0).
  우연한 0일과 가르기 위해 p0 = 하루 무승차 확률 추정 = max(활동 구간 안 무승차 비율, exp(-활동 구간 일평균 승차)),
  chance = p0 ** (앞·뒤 연속 무승차 일수). chance < 0.01 이고 연속 2일 이상이면 '강', 그 밖은 '약' [추정 규칙].
입력: data/interim/bus65_v7/est_*.parquet
출력: s01_node_activity.csv ((NODE, 월) 행), s01_daily_counts.csv, s01_monthly_counts.csv, s01_node_day.parquet (s03·s05 입력)
사용: python3 -I -B s01_node_activity.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from s00_common import *
import duckdb

q = " UNION ALL ".join(f"SELECT '{m}' AS ym, date, node, any_value(ars) AS ars, any_value(dong8) AS dong8, bool_or(imputed) AS imputed, "
                       f"SUM(board) AS board FROM read_parquet('{V7}/est_{m}.parquet') GROUP BY date, node" for m in MS)
ND = duckdb.sql(q).df().astype({"date": str, "node": str, "ars": "string", "dong8": "string"})
ND.to_parquet(OUT / "s01_node_day.parquet", index=False)
chk = duckdb.sql(f"SELECT count(*) FROM (SELECT date, node, count(DISTINCT ars) a FROM read_parquet('{V7}/est_*.parquet') GROUP BY 1,2) WHERE a>1").fetchone()[0]

# ---- 일별
days = [d for m in MS for d in month_days(m)]
act = ND[ND.board > 0]
sets = act.groupby("date").node.apply(set).to_dict()
rows, prev = [], None
for d in days:
    s = sets.get(d, set())
    ts = pd.Timestamp(d)
    rows.append(dict(date=d, ym=d[:6], dow="월화수목금토일"[ts.dayofweek], weekend=ts.dayofweek >= 5 or d in {"20240815", "20250815"},
                     imputed=d in IMPUTED, active_nodes=len(s), board=float(act.loc[act.date == d, "board"].sum()),
                     new_vs_prev=len(s - prev) if prev is not None and d[:6] == prevd[:6] else None,
                     gone_vs_prev=len(prev - s) if prev is not None and d[:6] == prevd[:6] else None))
    prev, prevd = s, d
DC = pd.DataFrame(rows)
DC.to_csv(OUT / "s01_daily_counts.csv", index=False, encoding="utf-8-sig")

# ---- (NODE, 월)
real = {m: [d for d in month_days(m) if d not in IMPUTED] for m in MS}
W = ND.pivot_table(index="node", columns="date", values="board", aggfunc="sum").reindex(columns=days).fillna(0)
info = ND.sort_values("date").groupby("node").agg(ars=("ars", "last"), dong8=("dong8", "last"))
out = []
for m in MS:
    R = W[real[m]].to_numpy()
    imp = [d for d in month_days(m) if d in IMPUTED]
    Imp = W[imp].to_numpy() if imp else np.zeros((len(W), 0))
    pos = R > 0
    anyr = pos.any(axis=1)
    first = np.where(anyr, pos.argmax(axis=1), -1)
    last = np.where(anyr, R.shape[1] - 1 - pos[:, ::-1].argmax(axis=1), -1)
    for i, node in enumerate(W.index):
        bm = R[i].sum() + Imp[i].sum()
        if bm <= 0:
            continue
        r = dict(node=node, ym=m, board_month=float(bm), real_days=R.shape[1], imputed_board=float(Imp[i].sum()),
                 active_imputed_only=bool(not anyr[i]))
        if anyr[i]:
            f, l = first[i], last[i]
            span = R[i, f:l + 1]
            z = span == 0
            runs, c = [], 0
            for v in z:
                c = c + 1 if v else 0
                runs.append(c)
            mean_span = span.mean()
            p0 = max(z.mean(), float(np.exp(-mean_span)))
            lead, tail = int(f), int(R.shape[1] - 1 - l)
            r.update(first_active=real[m][f], last_active=real[m][l], active_days=int(pos[i].sum()), lead_gap=lead, tail_gap=tail,
                     inside_zero_days=int(z.sum()), max_inside_zero_run=int(max(runs) if runs else 0),
                     median_daily_active=float(np.median(R[i][pos[i]])), mean_daily_span=float(mean_span), p0=p0,
                     chance_lead=p0 ** lead if lead else None, chance_tail=p0 ** tail if tail else None)
            k = []
            if lead:
                k.append("신설후보_강" if lead >= 2 and p0 ** lead < 0.01 else "신설후보_약")
            if tail:
                k.append("폐지후보_강" if tail >= 2 and p0 ** tail < 0.01 else "폐지후보_약")
            r["midmonth"] = ";".join(k)
        out.append(r)
A = pd.DataFrame(out).astype({"first_active": "string", "last_active": "string"})
pat = A.groupby("node").ym.apply(lambda s: "".join("1" if m in set(s) else "0" for m in MS)).rename("months_pattern")
allf = A.groupby("node").agg(first_active_all=("first_active", "min"), last_active_all=("last_active", "max"), active_days_all=("active_days", "sum"),
                             board_4m=("board_month", "sum"))
A = A.merge(pat, on="node").merge(allf, on="node").merge(info, left_on="node", right_index=True, how="left")
A["ars0"] = A.node.isin(ARS0_NODES)
A.to_csv(OUT / "s01_node_activity.csv", index=False, encoding="utf-8-sig")

# ---- 월별 요약
MC = []
for m in MS:
    a = A[A.ym == m]
    dm = DC[(DC.ym == m) & ~DC.imputed]
    MC.append(dict(ym=m, active_nodes=len(a), active_nodes_real_days=int((~a.active_imputed_only).sum()), active_imputed_only=int(a.active_imputed_only.sum()),
                   daily_min=int(dm.active_nodes.min()), daily_min_date=dm.loc[dm.active_nodes.idxmin(), "date"], daily_max=int(dm.active_nodes.max()),
                   daily_max_date=dm.loc[dm.active_nodes.idxmax(), "date"], daily_mean_weekday=dm.loc[~dm.weekend, "active_nodes"].mean(),
                   daily_mean_weekend=dm.loc[dm.weekend, "active_nodes"].mean(),
                   new_strong=int(a.midmonth.fillna("").str.contains("신설후보_강").sum()), gone_strong=int(a.midmonth.fillna("").str.contains("폐지후보_강").sum()),
                   new_weak=int(a.midmonth.fillna("").str.contains("신설후보_약").sum()), gone_weak=int(a.midmonth.fillna("").str.contains("폐지후보_약").sum()),
                   board=float(a.board_month.sum())))
MC = pd.DataFrame(MC)
MC.to_csv(OUT / "s01_monthly_counts.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("날짜·NODE에 ARS 여러 개:", chk)
print(MC.to_string(index=False))
print("months_pattern:", A.drop_duplicates("node").months_pattern.value_counts().to_dict())
s = A[A.midmonth.fillna("").str.contains("강")].sort_values("board_month", ascending=False)
print(s[["node", "ars", "ym", "board_month", "first_active", "last_active", "lead_gap", "tail_gap", "median_daily_active", "p0", "midmonth", "months_pattern"]].head(40).to_string(index=False))
