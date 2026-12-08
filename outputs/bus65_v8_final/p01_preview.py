"""p01 - 랩미팅 문서용 상위 정류장 미리보기 CSV (12/7 추정 기준, 버전 kt).

입력: Drive interim/bus65_v8/est_YYYYMM.parquet 4개 (12/7 추정), interim/bus_stop/stops_union.csv
  Drive 마운트 직접 읽기는 thrift 오류가 나므로 /private/tmp 스크래치에 한 개씩 복사해 필요한 행만 읽고 바로 삭제 (tables/scratch_copy_log.csv).
정류장 고르기 (2025-08, 14~16시 하루 평균 = 그 달 14~16시 합 / exists 일수, 12/7 보고서 검증 7과 같은 정의)
  1) 총승차(board) 1위
  2) 어린이·청소년·경로·장애인 건수 1위 (이미 뽑힌 정류장이면 다음 순위)
  3) 같은 4유형 비율(유형 승차 / board) 1위. 하루 평균 board 가 중앙값(exists 일수 > 0 정류장) 이상인 정류장만. 이미 뽑힌 정류장이면 다음 순위
출력: Drive interim/bus65_v8_final/preview/{ARS}_{정류장이름}.csv (utf-8-sig, 2,976행)
  열: ars, node, stop_nm, date(YYYY-MM-DD), hour, daytype(평일/주말, 8/15 평일), is_holiday(8/15 1, 나머지 0), exists, imputed(12/7 추정 대체값 날짜 1),
      x, y, dong8, gu_nm, dong_nm(그 달 값, stops_union.csv 달별 열), board, n_gen, n_child, n_teen, n_eld, n_dis(버전 kt), wait_min ~ hum_kma_krig(빈칸)
  tables/p01_select.csv, p01_check.csv, p01_summary.csv, p01_peak_hour.csv, p01_example_22019.csv, p01_timing.csv
사용: python3 -I -B p01_preview.py
"""
import sys, re, time, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

T0 = time.time()
TIM = []
tick = lambda step, t: TIM.append(dict(step=step, sec=round(time.time() - t, 1)))
TY = ["gen", "child", "teen", "eld", "dis"]
KOR = {"gen": "일반", "child": "어린이", "teen": "청소년", "eld": "경로", "dis": "장애인"}
ECOL = ["ars", "node", "date", "hour", "daytype", "is_holiday", "exists", "imputed", "board"] + [f"n_{t}_kt" for t in TY]
COLS = ["ars", "node", "stop_nm", "date", "hour", "daytype", "is_holiday", "exists", "imputed", "x", "y", "dong8", "gu_nm", "dong_nm", "board",
        "n_gen", "n_child", "n_teen", "n_eld", "n_dis", "wait_min", "sdot_ids", "n_sdot", "temp_sdot", "hum_sdot", "temp_kma_krig", "hum_kma_krig"]
PV = NEW / "preview"
PV.mkdir(exist_ok=True)


def safe(s: str) -> str:  # outputs/stops_final/s00_common.py safe() 그대로
    s = nfc(str(s))
    s = re.sub(r'[/\\:*?"<>|]', "_", s)
    m = re.match(r"^(\s*)(.*?)(\s*)$", s, re.S)
    return "_" * len(m.group(1)) + m.group(2) + "_" * len(m.group(3))


U = load_stops().set_index("node")
# 열 순서 확인: interim/bus_stop/schema_columns.csv 에서 topis_daily_avg 를 빼고 daytype 뒤에 is_holiday
SC = list(pd.read_csv(INTERIM / "bus_stop" / "schema_columns.csv", dtype=str).column)
SC2 = [c for c in SC if c != "topis_daily_avg"]
SC2.insert(SC2.index("daytype") + 1, "is_holiday")
assert SC2 == COLS, SC2

# ---- 1) 2025-08 읽기 + 정류장 고르기
t = time.time()
with TempCopy(OLD / "est_202508.parquet") as f:
    tick("copy est_202508", t); t = time.time()
    E8 = pd.read_parquet(f, columns=ECOL)
tick("read est_202508 (전체 정류장)", t); t = time.time()
x = E8[E8.hour.isin([14, 15, 16]) & E8.exists]
s = x.groupby("node")[["board"] + [f"n_{t}_kt" for t in TY]].sum()
s["exists_days"] = E8[E8.exists].groupby("node").date.nunique()
s = s[s.exists_days > 0]
avg = s[["board"] + [f"n_{t}_kt" for t in TY]].div(s.exists_days, axis=0)
avg.columns = ["board"] + TY
med = avg.board.median()
picked, sel = [], []


def pick(series, reason):
    for rank, n in enumerate(series.sort_values(ascending=False).index, 1):
        if n not in picked:
            picked.append(n)
            sel.append(dict(order=len(picked), ars=U.ars[n], node=n, stop_nm=U.stop_nm_202508[n] or U.stop_nm[n], gu_nm=U.gu_nm_202508[n],
                            dong_nm=U.dong_nm_202508[n], reason=reason, rank_used=rank, value=series[n], board_1416_daily=avg.board[n]))
            return


pick(avg.board, "총승차 1위")
for t_ in ["child", "teen", "eld", "dis"]:
    pick(avg[t_], f"{KOR[t_]} 건수 1위")
big = avg[avg.board >= med]
for t_ in ["child", "teen", "eld", "dis"]:
    pick(big[t_] / big.board, f"{KOR[t_]} 비율 1위 (하루 평균 승차 >= 중앙값 {med:.1f})")
SEL = pd.DataFrame(sel)
save_tab(SEL, "p01_select.csv")
print(SEL.to_string(index=False), flush=True)
nodes = SEL.node.tolist()
tick("select", t)

# ---- 2) 4개월 해당 정류장 행
parts = {"202508": E8[E8.node.isin(nodes)].copy()}
del E8, x
for m in ["202407", "202408", "202507"]:
    t = time.time()
    with TempCopy(OLD / f"est_{m}.parquet") as f:
        tick(f"copy est_{m}", t); t = time.time()
        parts[m] = pd.read_parquet(f, columns=ECOL, filters=[("node", "in", nodes)])
    tick(f"read est_{m} (9곳)", t)
    print(m, len(parts[m]), flush=True)

# ---- 3) CSV
t = time.time()
chk, allrows = [], []
for n in nodes:
    u = U.loc[n]
    rows = []
    for m in MS:
        E = parts[m][parts[m].node == n].sort_values(["date", "hour"])
        assert len(E) == len(month_days(m)) * 24
        D = pd.DataFrame({"ars": u.ars, "node": n, "stop_nm": u.stop_nm,
                          "date": E.date.str[:4] + "-" + E.date.str[4:6] + "-" + E.date.str[6:], "hour": E.hour.astype(int).to_numpy(),
                          "daytype": E.daytype.map({"weekday": "평일", "weekend": "주말"}).to_numpy(), "is_holiday": E.is_holiday.astype(int).to_numpy(),
                          "exists": E.exists.to_numpy(), "imputed": E.imputed.astype(int).to_numpy()})
        for c in ["x", "y", "dong8", "gu_nm", "dong_nm"]:
            D[c] = u[f"{c}_{m}"]
        D["board"] = E.board.to_numpy()
        for t_ in TY:
            D[f"n_{t_}"] = E[f"n_{t_}_kt"].to_numpy()
        rows.append(D)
    X = pd.concat(rows, ignore_index=True).reindex(columns=COLS)
    fn = f"{safe(u.ars + '_' + u.stop_nm)}.csv"
    tmp = SCR / "out_tmp" / fn
    X.to_csv(tmp, index=False, encoding="utf-8-sig")
    shutil.copyfile(tmp, PV / fn)
    assert (PV / fn).stat().st_size == tmp.stat().st_size
    tmp.unlink()
    # 점검: Drive 에 쓴 파일을 다시 읽어서
    Y = pd.read_csv(PV / fn, encoding="utf-8-sig", dtype={"ars": str, "node": str, "dong8": str})
    ex = Y.exists.astype(bool)
    ns = Y[[f"n_{t_}" for t_ in TY]].sum(1, min_count=5)
    num = Y[["board"] + [f"n_{t_}" for t_ in TY]]
    chk.append(dict(ars=u.ars, stop_nm=u.stop_nm, file=fn, rows=len(Y), date_hour_unique=int((~Y.duplicated(["date", "hour"])).sum()),
                    dates=Y.date.nunique(), exists_true_rows=int(ex.sum()),
                    sum_minus_board_absmax=float((ns - Y.board)[ex].abs().max()),
                    rows_sum_ne_board_1e6=int(((ns - Y.board).abs() > 1e-6)[ex].sum()),
                    exists_false_rows_all_blank=bool(num[~ex].isna().all().all()), exists_true_blank_cells=int(num[ex].isna().sum().sum()),
                    neg_cells=int((num < 0).sum().sum()), holiday_rows=int(Y.is_holiday.sum()),
                    holiday_daytype=";".join(Y[Y.is_holiday == 1].daytype.unique()), imputed_dates=";".join(sorted(Y[Y.imputed == 1].date.unique())),
                    blank7=bool(Y[COLS[-7:]].isna().all().all()), cols_ok=list(Y.columns) == COLS))
    Y["node"] = n
    allrows.append(Y)
tick("write+check 9 CSV", t)
CK = pd.DataFrame(chk)
save_tab(CK, "p01_check.csv")
print(CK.to_string(index=False), flush=True)

# ---- 4) 문서용 요약 (2025-08 평일)
A = pd.concat(allrows)
w = A[(A.date.str[:7] == "2025-08") & (A.daytype == "평일") & A.exists.astype(bool)]
sm = []
pk = []
for n in nodes:
    g = w[w.node == n]
    nd = g.date.nunique()
    h3 = g[g.hour.isin([14, 15, 16])][["board"] + [f"n_{t_}" for t_ in TY]].sum() / nd
    r = dict(ars=U.ars[n], stop_nm=U.stop_nm[n], reason=SEL.set_index("node").reason[n], weekdays=nd, board=h3.board)
    for t_ in TY:
        r[f"n_{t_}"] = h3[f"n_{t_}"]
    for t_ in TY:
        r[f"pct_{t_}"] = 100 * h3[f"n_{t_}"] / h3.board
    sm.append(r)
    hh = g.groupby("hour")[["board"] + [f"n_{t_}" for t_ in TY]].sum() / nd
    p = dict(ars=U.ars[n], stop_nm=U.stop_nm[n])
    for c in ["board"] + [f"n_{t_}" for t_ in TY]:
        p[f"peak_{c}"] = int(hh[c].idxmax())
        p[f"peak_{c}_val"] = hh[c].max()
    pk.append(p)
SM, PK = pd.DataFrame(sm), pd.DataFrame(pk)
save_tab(SM, "p01_summary.csv")
save_tab(PK, "p01_peak_hour.csv")
ex22 = A[(A.ars == "22019") & (A.date == "2025-08-12") & (A.hour == 15)].drop(columns=["node"]).copy()
ex22.insert(1, "node", U.index[U.ars == "22019"][0])
save_tab(ex22[COLS], "p01_example_22019.csv")
pd.set_option("display.width", 250)
print(SM.round(2).to_string(index=False))
print(PK.round(1).to_string(index=False))
print(ex22[COLS].T.to_string())
TIM.append(dict(step="total", sec=round(time.time() - T0, 1)))
save_tab(pd.DataFrame(TIM), "p01_timing.csv")
print(pd.DataFrame(TIM).to_string(index=False))
