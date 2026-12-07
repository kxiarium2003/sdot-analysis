"""s01 - 시간대 비중 η.

η_rep(m,w,h): v6 s01_report_bus_hour.csv(월보 7·8·9쪽 전체/주중/주말 버스 열)의 주중·주말 값 ÷ 24시간 합.
  - 2025-07: 표 수준이 15쪽 버스 유형별(승차기준) 값보다 작다(오류). 비중만 쓰므로 그대로 사용.
  - 2025-08 주말: 24칸이 2025-07 주말과 같으면 2025-07 주말 비중을 쓴다 [가정].
η_D25(m,w,h): D25 기반 B(board)의 (월, 평일/주말) 시간 합 ÷ 24시간 합. 8/15는 주말.
입력: SCRATCH/v6/est_YYYYMM.parquet (date, hour, board)
출력: s01_eta.csv, s01_eta_compare.csv, s01_board_date_hour.csv, s01_report_level.csv, s01_log.txt
사용: python3 -I s01_eta.py <SCRATCH>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

SCR = Path(sys.argv[1])
log = []

# ---- 보고서 표
h = pd.read_csv(V6 / "s01_report_bus_hour.csv", dtype={"ym": str})
P = h.pivot_table(index="hour", columns=["ym", "daytype"], values="bus", aggfunc="sum")
same = bool((P[("202508", "주말")] == P[("202507", "주말")]).all())
log.append(f"2025-08 주말 24칸 == 2025-07 주말 24칸: {same}")
tot = pd.read_csv(V6 / "s01_report_bus_total.csv", dtype={"ym": str})
log.append("s01_report_bus_total.csv 열: " + ", ".join(tot.columns))

rows = []
for m in MS:
    for dt_rep, dt in [("주중", "평일"), ("주말", "주말")]:
        src_m, flag = m, ""
        if m == "202508" and dt == "주말" and same:
            src_m, flag = "202507", "2025-08 주말 표가 2025-07 주말 표 복사본 -> 2025-07 주말 비중 사용 [가정]"
        col = P[(src_m, dt_rep)]
        e = col / col.sum()
        note = flag
        if src_m == "202507":
            note = (note + "; " if note else "") + "2025-07 표 수준 오류(비중만 사용)"
        for hr, v in e.items():
            rows.append(dict(ym=m, daytype=dt, hour=int(hr), version="rep", eta=v, report_value=col[hr], src_ym=src_m, note=note))

# ---- D25 B
bdh = []
for m in MS:
    b = pd.read_parquet(SCR / f"v6/est_{m}.parquet", columns=["date", "hour", "board", "imputed"])
    b["hour"] = b.hour.astype(int)
    g = b.groupby(["date", "hour"], as_index=False).agg(board=("board", "sum"), imputed=("imputed", "max"))
    g["ym"] = m
    bdh.append(g)
bdh = pd.concat(bdh)
bdh["date"] = bdh.date.astype(str)
bdh["daytype"] = daytype(bdh.date)
bdh["daytype_v6"] = v6_daytype(bdh.date)
bdh.to_csv(OUT / "s01_board_date_hour.csv", index=False, encoding="utf-8-sig")
for (m, dt), g in bdh.groupby(["ym", "daytype"]):
    s = g.groupby("hour").board.sum()
    nd = g.date.nunique()
    for hr, v in (s / s.sum()).items():
        rows.append(dict(ym=m, daytype=dt, hour=int(hr), version="d25", eta=v, report_value=np.nan, src_ym=m, note=f"D25 B {nd}일 합"))
E = pd.DataFrame(rows)
E.to_csv(OUT / "s01_eta.csv", index=False, encoding="utf-8-sig")

# ---- 비교: 상관, 최대 차
cmp = []
for (m, dt), g in E.groupby(["ym", "daytype"]):
    x = g[g.version == "rep"].set_index("hour").eta.sort_index()
    y = g[g.version == "d25"].set_index("hour").eta.sort_index()
    d = x - y
    nd = bdh[(bdh.ym == m) & (bdh.daytype == dt)].date.nunique()
    cmp.append(dict(ym=m, daytype=dt, days_d25=nd, pearson=np.corrcoef(x, y)[0, 1], max_absdiff_pp=100 * d.abs().max(),
                    hour_of_max=int(d.abs().idxmax()), diff_at_max_pp=100 * d[d.abs().idxmax()],
                    rep_src=g[g.version == "rep"].src_ym.iloc[0]))
C = pd.DataFrame(cmp)
C.to_csv(OUT / "s01_eta_compare.csv", index=False, encoding="utf-8-sig")

# ---- 보고서 수준 대 D25 일평균 (2025-07 오류 크기 확인)
lv = []
for m in MS:
    for dt_rep, dt in [("주중", "평일"), ("주말", "주말")]:
        g = bdh[(bdh.ym == m) & (bdh.daytype == dt)]
        g6 = bdh[(bdh.ym == m) & (bdh.daytype_v6 == dt)]
        lv.append(dict(ym=m, daytype=dt, report_hour_table_sum=P[(m, dt_rep)].sum(),
                       d25_daily_mean_v7=g.board.sum() / g.date.nunique(), d25_daily_mean_v6daytype=g6.board.sum() / g6.date.nunique()))
L = pd.DataFrame(lv)
L["report_over_d25_v6daytype"] = L.report_hour_table_sum / L.d25_daily_mean_v6daytype
L.to_csv(OUT / "s01_report_level.csv", index=False, encoding="utf-8-sig")
log.append(L.round(4).to_string())
log.append(C.round(4).to_string())
(OUT / "s01_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
print("\n".join(log))
