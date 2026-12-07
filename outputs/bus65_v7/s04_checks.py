"""s04 - 점검 모음.

- 셀마다 Σ_t = B (v7a, d, v7b), 음수·B 초과 칸
- 서울 유형 합 비중 = s_t (월 x 평일/주말)
- 8/15 주말 처리, 평일/주말 날 수
- 8/15 처리 변경(v6 평일 -> v7 주말)의 그날 유형 추정 변화: v6 est_* 대 v7a a_*
입력: s03_check_YM.csv, s03_daily_YM.csv
출력: s04_checks.csv, s04_share_vs_s.csv, s04_0815_compare.csv
사용: python3 -I s04_checks.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

S = s_t()
rows, sh = [], []
for m in MS:
    c = pd.read_csv(OUT / f"s03_check_{m}.csv", index_col=0).value
    for v in ["a", "d", "b"]:
        rows.append(dict(ym=m, 항목=f"{v}: 칸별 |Σ_t - B| 최대", 값=float(c[f"{v}_cell_sum_absdiff_max"]), 통과=float(c[f"{v}_cell_sum_absdiff_max"]) < 1e-6))
        rows.append(dict(ym=m, 항목=f"{v}: 음수 칸 수", 값=int(c[f"{v}_neg_cells"]), 통과=int(c[f"{v}_neg_cells"]) == 0))
        rows.append(dict(ym=m, 항목=f"{v}: 유형값 > B 칸 수", 값=int(c[f"{v}_over_board_cells"]), 통과=int(c[f"{v}_over_board_cells"]) == 0))
        for dt in ["평일", "주말"]:
            for t in TYPES:
                k = f"share_{v}_{dt}_{TCOL[t]}"
                sh.append(dict(ym=m, version=v, daytype=dt, type=t, share=float(c[k]),
                               s_t=S[(S.ym == m) & (S.daytype == dt) & (S.type == t)].s.iloc[0], diff=float(c[k + "_minus_s"])))
    rows.append(dict(ym=m, 항목="평일 날 수", 값=int(c["days_평일"]), 통과=None))
    rows.append(dict(ym=m, 항목="주말 날 수(8/15 포함)", 값=int(c["days_주말"]), 통과=None))
    for k in c.index:
        if k.startswith("daytype_"):
            rows.append(dict(ym=m, 항목=k, 값=c[k], 통과=(c[k] == "주말") if k.startswith("daytype_2") else None))
    for k in ["v7b_capped_cells", "v7b_capped_first_round_excess", "v7b_max_cap_rounds", "v7b_day_absdiff_max", "parquet_bytes", "rows", "q_A_missing_rows",
              "stops", "stops_multi_dong", "stops_no_dong", "board_no_dong"]:
        rows.append(dict(ym=m, 항목=k, 값=c[k], 통과=None))
    # MD5: 202508 은 s03 안에서(첫 실행), 나머지는 s03b_upload 에서 대조
    up = OUT / f"s03b_upload_{m}.csv"
    md5 = pd.read_csv(up, index_col=0).value["md5_match"] if up.exists() else c.get("md5_match", "미실행")
    rows.append(dict(ym=m, 항목="Drive 업로드 MD5 일치", 값=md5, 통과=str(md5) == "True"))
SH = pd.DataFrame(sh)
SH.to_csv(OUT / "s04_share_vs_s.csv", index=False, encoding="utf-8-sig")
for (m, v), g in SH.groupby(["ym", "version"]):
    mx = g["diff"].abs().max()
    rows.append(dict(ym=m, 항목=f"{v}: 서울 유형 비중 - s_t 최대 절대차", 값=mx, 통과=(mx < 1e-9) if v == "d" else None))
C = pd.DataFrame(rows)
C.to_csv(OUT / "s04_checks.csv", index=False, encoding="utf-8-sig")

# ---- 8/15
V6C = {"경로": "est_eld", "어린이": "est_child", "청소년": "est_teen", "장애인": "est_dis", "일반": "est_gen"}
cmp = []
for m in ["202408", "202508"]:
    d = pd.read_csv(OUT / f"s03_daily_{m}.csv", dtype={"date": str})
    x = d[d.date == f"{m}15"].iloc[0]
    wk = d[(d.daytype == "평일")]
    we = d[(d.daytype == "주말") & (d.date != f"{m}15")]
    for t in TYPES:
        a, v6 = x[f"a_{TCOL[t]}"], x[V6C[t]]
        cmp.append(dict(date=f"{m}15", type=t, board=x.board, v6=v6, v7a=a, v7a_minus_v6=a - v6, v7a_over_v6=a / v6,
                        v6_share=v6 / x.board, v7a_share=a / x.board,
                        v7a_평일평균_share=(wk[f"a_{TCOL[t]}"].sum() / wk.board.sum()), v7a_다른주말평균_share=(we[f"a_{TCOL[t]}"].sum() / we.board.sum()),
                        board_over_평일평균=x.board / wk.board.mean(), board_over_다른주말평균=x.board / we.board.mean()))
X = pd.DataFrame(cmp)
X.to_csv(OUT / "s04_0815_compare.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(C.to_string()); print(SH.groupby(["version", "ym"])["diff"].apply(lambda s: s.abs().max()).to_string()); print(X.round(4).to_string())
