"""s02 - 단계 1. 보고서로 계산한 유형별 하루 버스 승차 R_t(m,w).

k_t(m) = Σ_j f_{t,j} x b_j   (11쪽 통행행태 비율 f, 버스 승차 횟수 b: s01 BUS_N, 3회 이상 '버스+지하철'은 n/2 [가정, v6·v7 과 같음])
R_t(m,w) = T_t(m,w) x k_t(m)  (T: 10쪽 '전체' 행(= 버스+지하철+버스+지하철 행 합) 주중평균(A)/주말평균(B))
대상 6유형(일반·어린이·청소년·경로·장애인·기타). 추정에서는 기타를 일반에 넣는다.
점검: Σ_6 R_t vs 8·9쪽 버스 전체(주중/주말), 15쪽 버스 유형별(승차기준) 전체.
출력: tables/s02_k.csv, s02_R.csv, s02_R_check.csv
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

A = read_tab("s01_types.csv", dtype={"ym": str})
B = read_tab("s01_pattern.csv", dtype={"ym": str})
D = read_tab("s01_bus_total.csv", dtype={"ym": str})

k = B.assign(w=B.pct / 100 * B.bus_boards).groupby(["ym", "type"]).w.sum().rename("k").reset_index()
k = k[k.type.isin(TYPES6)]
save_tab(k.pivot(index="ym", columns="type", values="k")[TYPES6].reset_index(), "s02_k.csv")

a = A[(A.row == "전체") & A.type.isin(TYPES6) & A.period.isin(["주중평균", "주말평균"])].copy()
a["daytype"] = a.period.map({"주중평균": "weekday", "주말평균": "weekend"})
R = a.merge(k, on=["ym", "type"])
R["R"] = R.trips * R.k
R = R[["ym", "daytype", "type", "trips", "k", "R"]]
R["s"] = R.R / R.groupby(["ym", "daytype"]).R.transform("sum")
save_tab(R, "s02_R.csv")

S = R.groupby(["ym", "daytype"]).R.sum().rename("sumR6").reset_index()
dmap = {"주중": "weekday", "주말": "weekend"}
D = D[D.daytype.isin(dmap)].assign(daytype=lambda x: x.daytype.map(dmap))
S = S.merge(D[["ym", "daytype", "bus_total", "bus_total_bytype"]], on=["ym", "daytype"])
S["sumR_over_p89"] = S.sumR6 / S.bus_total
S["sumR_over_p15"] = S.sumR6 / S.bus_total_bytype
S["note"] = ""
S.loc[S.ym == "202507", "note"] = "7·8·9쪽 표 수준 오류(v7 확인)"
S.loc[(S.ym == "202508") & (S.daytype == "weekend"), "note"] = "9쪽 시간대 칸이 2025-07 복사본(전체 행은 정상)"
save_tab(S, "s02_R_check.csv")
pd.set_option("display.width", 220)
print(R.pivot_table(index=["ym", "daytype"], columns="type", values="R")[TYPES6].round(0).to_string())
print(S.round(4).to_string(index=False))
