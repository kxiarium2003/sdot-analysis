"""f01 - 2024-08 승차 격자 B(s,d,h) 다시 만들기 (변경 1-1).

  - 실측 30일(2024-08-20 포함): D25 서울시 정류장/역사별 수단 출발지/도착지 정보 kscc_dx_ra_od_202408/ 의 일별 CSV 를 그대로 합산
    (승차 정류장 x 시간대, 하차 구분 없이 합)
  - 2024-08-21 (D25 파일 없음): D16 서울시 버스 정류장별 시간대별 승하차 데이터 8월 정류장 x 시간대 합(노선 합) - D25 실측 30일 합.
    하루치 전부를 8/21 에 둔다. 음수 칸은 0 (칸 수·합 보고). imputed = True
  - exists: stops_final 규칙. 활동일 = 승차 > 0 인 날(실측 30일 + 8/21). 그 달 첫 활동일 <= date <= 마지막 활동일.
    exists False 칸 board = NaN.
  - 확인(값 변경 없음): 2024-08-20 서울 시간대 분포 vs 같은 달 다른 화요일(8/6, 8/13, 8/27).
    D15 서울시 버스노선별 정류장별 승하차 데이터(BUS_STATION_BOARDING_MONTH_202408.csv) 일별 서울 합 vs D25 일별 합
    (11/? est_v2 EDA 의 "D25가 D15보다 2.8% 적다" 판단 근거 재현)
원자료는 임시 폴더(V8_SCRATCH/raw)에 한 파일씩 복사해 처리 후 바로 삭제 (tables/scratch_copy_log.csv).
출력: Drive interim/bus65_v8_final/board_202408.parquet (node, ars, dong8, date, hour, exists, imputed, board)
      tables/f01_board_check.csv, f01_impute_0821.csv, f01_hour_0820.csv, f01_day_d15_d25.csv, f01_stop_ratio_tue.csv, f01_exists_change.csv
사용: python3 -I -B f01_board_202408.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

YM = "202408"
U = load_stops()
NODES = U.node.to_numpy()
nid = {n: i for i, n in enumerate(NODES)}
NS = len(NODES)
days = month_days(YM)
nd = len(days)
HC = [f"승객_수_{h:02d}시" for h in range(24)]
BID = "승차_정류장/역사_ID"
OBS = [d for d in days if d != "20240821"]
TUE = ["20240806", "20240813", "20240820", "20240827"]

# ---- D25 실측 30일
B = np.zeros((nd, 24, NS))
day_all = {}            # 9자리 승차 ID 전체 일 합
hour_all = {}           # 화요일: 9자리 전체 시간대 합
node_day_all = {}       # 화요일: 9자리 전체 정류장별 일 합 (D15 대조)
FILES = d25_files(YM)   # 월 폴더의 일별 CSV (f00_common.d25_files 설명 참고)
assert "20240820" in FILES, "중단 조건: 2024-08 D25 에 20240820 파일 없음"
assert "20240821" not in FILES
assert sorted(FILES) == OBS, sorted(set(OBS) ^ set(FILES))
for d in OBS:
    with TempCopy(FILES[d]) as f:
        x = pd.read_csv(f, encoding="cp949", dtype={BID: str, "기준_날짜": str}, usecols=["기준_날짜", BID] + HC)
    assert (x["기준_날짜"] == d).all() and len(x) > 0, d
    x[HC] = x[HC].fillna(0)
    g = x.groupby(BID)[HC].sum()
    g9 = g[g.index.str.fullmatch(r"\d{9}")]
    day_all[d] = float(g9.to_numpy().sum())
    if d in TUE:
        hour_all[d] = g9.sum().to_numpy()
        node_day_all[d] = g9.sum(1)
    gi = g9[g9.index.isin(nid)]
    B[days.index(d), :, gi.index.map(nid).to_numpy()] = gi.to_numpy()
    print(d, int(g9.to_numpy().sum()), flush=True)

# ---- D16 8월 정류장 x 시간대 합 -> 8/21
with TempCopy(d16_path(YM)) as f:
    d16 = pd.read_csv(f, encoding="cp949", dtype=str)
on = {c: int(c.split("시")[0]) for c in d16.columns if c.endswith("시승차총승객수")}
assert sorted(on.values()) == list(range(24)), on
d16 = d16[["표준버스정류장ID"] + list(on)].rename(columns=on | {"표준버스정류장ID": "node"})
for h in range(24):
    d16[h] = pd.to_numeric(d16[h]).fillna(0)
d16 = d16[d16.node.str.fullmatch(r"\d{9}")].groupby("node")[list(range(24))].sum()
D16S = np.zeros((24, NS))
d16i = d16[d16.index.isin(nid)]
D16S[:, d16i.index.map(nid).to_numpy()] = d16i.to_numpy().T
rest = B.sum(0)                                   # D25 실측 30일 합 (24, NS)
m2 = D16S - rest
neg = m2 < 0
imp = dict(d16_month_board_study=D16S.sum(), d16_month_board_all9=float(d16.to_numpy().sum()), d25_30days_study=rest.sum(),
           diff_before_clip=m2.sum(), neg_cells=int(neg.sum()), neg_sum=float(m2[neg].sum()), neg_stops=int(neg.any(0).sum()),
           cells=int(m2.size), board_0821=float(np.clip(m2, 0, None).sum()),
           d16_stops_not_in_d25_month=int(((D16S.sum(0) > 0) & (rest.sum(0) == 0)).sum()))
B[days.index("20240821")] = np.clip(m2, 0, None)
print(imp, flush=True)
save_tab(pd.DataFrame([imp]), "f01_impute_0821.csv")

# ---- exists (stops_final 규칙)
act = B.sum(1) > 0                                 # (nd, NS) 활동일
di = np.array([int(d) for d in days])
first = np.where(act.any(0), di[np.argmax(act, 0)], 99999999)
last = np.where(act.any(0), di[nd - 1 - np.argmax(act[::-1], 0)], 0)
EX = (di[:, None] >= first[None, :]) & (di[:, None] <= last[None, :])   # (nd, NS)

# ---- 격자 (node, date, hour 순서 = 12/7 board 파일과 같음)
flat = lambda a: a.transpose(2, 0, 1).reshape(-1)
G = pd.DataFrame({"node": np.repeat(NODES, nd * 24), "date": np.tile(np.repeat(days, 24), NS),
                  "hour": np.tile(np.arange(24, dtype=np.int8), NS * nd)})
u = U.set_index("node")
G["ars"] = G.node.map(u.ars)
G["dong8"] = G.node.map(u[f"dong8_{YM}"])
ex = np.repeat(EX.T, 24, axis=1).reshape(-1)
G["exists"] = ex
G["imputed"] = G.date.eq("20240821")
bv = flat(B)
lost = bv[~ex].sum()
G["board"] = np.where(ex, bv, np.nan)
assert G.loc[G.exists, "dong8"].ne("").all()
G = G[["node", "ars", "dong8", "date", "hour", "exists", "imputed", "board"]]

# ---- 12/7 board 와 대조
O = pd.read_parquet(OLD / f"board_{YM}.parquet")
assert (O.node.to_numpy() == G.node.to_numpy()).all() and (O.date.to_numpy() == G.date.to_numpy()).all() and (O.hour.to_numpy() == G.hour.to_numpy()).all()
same_days = ~G.date.isin(["20240820", "20240821"])
dif = (G.board.fillna(0) - O.board.fillna(0))[same_days].abs()
chk = dict(ym=YM, rows=len(G), exists_rows=int(G.exists.sum()), exists_rows_1207=int(O.exists.sum()),
           exists_changed_cells=int((G.exists != O.exists).sum()),
           exists_F_to_T=int((~O.exists & G.exists).sum()), exists_T_to_F=int((O.exists & ~G.exists).sum()),
           stops_exists_any=int(G[G.exists].node.nunique()), board_month=G.board.sum(), board_month_1207=O.board.sum(),
           board_0820_raw=G[G.date == "20240820"].board.sum(), board_0820_1207_imputed=O[O.date == "20240820"].board.sum(),
           board_0821_new=G[G.date == "20240821"].board.sum(), board_0821_1207_imputed=O[O.date == "20240821"].board.sum(),
           other29_cell_absdiff_max=float(dif.max()), board_lost_exists_false=float(lost))
print(chk, flush=True)
save_tab(pd.DataFrame([chk]), "f01_board_check.csv")
ec = G.loc[G.exists != O.exists, ["node", "date"]].drop_duplicates()
ec["exists_new"] = ec.index.map(G.exists)
ec["exists_1207"] = ec.index.map(O.exists)
save_tab(ec.groupby(["node", "exists_new", "exists_1207"]).date.agg(["min", "max", "count"]).reset_index(), "f01_exists_change.csv")
write_parquet_drive(G, f"board_{YM}.parquet")

# ---- 확인: 2024-08-20 시간대 분포 vs 다른 화요일
rows = []
study_hour = {d: B[days.index(d)].sum(1) for d in TUE}
for scope, H in [("연구 정류장 10,740", study_hour), ("D25 9자리 승차 ID 전체", hour_all)]:
    oth = np.mean([H[d] / H[d].sum() for d in TUE if d != "20240820"], axis=0)
    for d in TUE:
        sh = H[d] / H[d].sum()
        r = dict(scope=scope, date=d, total=H[d].sum(), share_0_4h=sh[:5].sum(), share_21_23h=sh[21:].sum())
        diff = sh - oth
        r["max_absdiff_vs_other_tue_pp"] = 100 * np.abs(diff).max()
        r["max_absdiff_hour"] = int(np.abs(diff).argmax())
        for h in range(24):
            r[f"h{h:02d}"] = sh[h]
        rows.append(r)
    old_imp = O[O.date == "20240820"].groupby("hour").board.sum().reindex(range(24)).to_numpy()
    if scope.startswith("연구"):
        sh = old_imp / old_imp.sum()
        r = dict(scope=scope, date="20240820(12/7 D16 보간값)", total=old_imp.sum(), share_0_4h=sh[:5].sum(), share_21_23h=sh[21:].sum(),
                 max_absdiff_vs_other_tue_pp=100 * np.abs(sh - oth).max(), max_absdiff_hour=int(np.abs(sh - oth).argmax()))
        r.update({f"h{h:02d}": sh[h] for h in range(24)})
        rows.append(r)
    rows.append(dict(scope=scope, date="다른 화요일 3일 평균", **{f"h{h:02d}": oth[h] for h in range(24)},
                     share_0_4h=oth[:5].sum(), share_21_23h=oth[21:].sum()))
HT = pd.DataFrame(rows)
save_tab(HT, "f01_hour_0820.csv")
print(HT[["scope", "date", "total", "share_0_4h", "share_21_23h", "max_absdiff_vs_other_tue_pp", "max_absdiff_hour"]].to_string(index=False))

# ---- D15 일별 서울 합 vs D25
with TempCopy(D15D / f"BUS_STATION_BOARDING_MONTH_{YM}.csv") as f:
    d15 = pd.read_csv(f, encoding="cp949", dtype=str, usecols=["사용일자", "표준버스정류장ID", "승차총승객수"])
d15["승차총승객수"] = pd.to_numeric(d15["승차총승객수"]).fillna(0)
d15 = d15[d15["표준버스정류장ID"].str.fullmatch(r"\d{9}", na=False)]
d15_day = d15.groupby("사용일자")["승차총승객수"].sum()
d15_day_study = d15[d15["표준버스정류장ID"].isin(nid)].groupby("사용일자")["승차총승객수"].sum()
DD = pd.DataFrame({"date": days})
DD["weekday"] = DD.date.map(lambda d: "월화수목금토일"[wd_of(d)])
DD["d25_all9"] = DD.date.map(day_all)
DD["d15_all9"] = DD.date.map(d15_day)
DD["d25_over_d15_all9"] = DD.d25_all9 / DD.d15_all9
DD["d25_study"] = DD.date.map(lambda d: B[days.index(d)].sum() if d != "20240821" else np.nan)
DD["d15_study"] = DD.date.map(d15_day_study)
DD["d25_over_d15_study"] = DD.d25_study / DD.d15_study
DD["board_0821_imputed_study"] = np.where(DD.date == "20240821", B[days.index("20240821")].sum(), np.nan)
save_tab(DD, "f01_day_d15_d25.csv")
print(DD.to_string(index=False))
# 정류장별 D25/D15 (화요일, D15 >= 10)
sr = []
for d in TUE:
    a = node_day_all[d]
    b = d15[d15["사용일자"] == d].groupby("표준버스정류장ID")["승차총승객수"].sum()
    j = pd.concat([a.rename("d25"), b.rename("d15")], axis=1).fillna(0)
    j = j[j.d15 >= 10]
    r = j.d25 / j.d15
    sr.append(dict(date=d, stops=len(j), p01=r.quantile(.01), p05=r.quantile(.05), p50=r.median(), p95=r.quantile(.95), p99=r.quantile(.99),
                   within10_share=float(((r - 1).abs() <= .1).mean()), sum_ratio=j.d25.sum() / j.d15.sum()))
SR = pd.DataFrame(sr)
save_tab(SR, "f01_stop_ratio_tue.csv")
print(SR.round(4).to_string(index=False))
