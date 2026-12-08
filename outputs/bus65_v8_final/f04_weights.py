"""f04 - 단계 4(2)(3) 다시 계산 (outputs/bus65_v8/s07_weights.py 를 바탕으로 D24 규칙만 바꿈, 변경 1-2).

D24 서울시 정류장별 사용자유형별 환승 승객수 및 환승시간 정보 가중치 (정류장 -> 정류장 환승, 승차 정류장 기준, 그 달 모든 날 합산;
12/7 추정 d24_dis_summary_YYYYMM.parquet 재사용)
  정류장 s 월 환승 건수 N(s) = Σ_{날, 시간대} 환승_수_합 (s 가 승차 정류장인 정류장 -> 정류장 환승)
  N(s) >= 100 : w_t(s,h) = c_t(s,h) / n(s,h)                 [d24_src = hour]
                그 시간대 n = 0 -> 정류장 한 달 비율             [stop_month]
  N(s) <  100 : 모든 시간대에 그 달 dong8 행정동 한 달 비율      [dong_month]
                행정동 비율 = 그 동 모든 연구 정류장(100건 미만 포함)의 유형 건수 합 / 환승_수_합 합
                행정동 합 0 또는 그 달 dong8 없음 -> 서울 한 달 비율 [city_month]
  대상: w_dis_d24 (세 버전 모두의 장애인), w_child_d24·w_teen_d24 (버전 d24 의 어린이·청소년)
  12/7 추정의 비교용 d24m(시간대 구분 없는 월 비율) 열은 이번에 만들지 않는다.
KT 가중치: 2024-08 은 f03 새 kt_202408, 나머지 달은 12/7 추정 kt_YYYYMM (바뀌지 않음)
출력: Drive interim/bus65_v8_final/weights_YYYYMM.parquet
  node, date, hour, w_child_kt, w_teen_kt, w_eld_kt, w_child_kt2, w_teen_kt2, w_child_d24, w_teen_d24, w_dis_d24,
  kt_src, kt_sh_pair, kt_sh_oall, kt_sh_city, d24_src, d24_month_n
  tables/f04_fallback.csv, f04_lt100.csv (100건 미만 정류장 수·승차 비중)
사용: python3 -I -B f04_weights.py YYYYMM[,YYYYMM]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

THR = 100
U = load_stops()
fb, lt = [], []
for ym in sys.argv[1].split(","):
    b = pd.read_parquet(src(f"board_{ym}.parquet"))
    k = pd.read_parquet(src(f"kt_{ym}.parquet")).drop(columns=["d25_board"])
    S = pd.read_parquet(OLD / f"d24_dis_summary_{ym}.parquet")
    TT = ["c_child", "c_teen", "c_dis"]
    d8 = U.set_index("node")[f"dong8_{ym}"]
    grid = pd.DataFrame({"node": np.repeat(U.node.to_numpy(), 24), "hour": np.tile(np.arange(24, dtype=np.int8), len(U))})
    grid = grid.merge(S[["node", "hour", "n"] + TT], on=["node", "hour"], how="left").fillna({"n": 0, **{c: 0 for c in TT}})
    sm = grid.groupby("node")[["n"] + TT].sum()                       # 정류장 한 달
    sm["dong8"] = sm.index.map(d8)
    dm = sm[sm.dong8 != ""].groupby("dong8")[["n"] + TT].sum()          # 행정동 한 달 (모든 정류장)
    cm = sm[["n"] + TT].sum()                                          # 서울 한 달
    grid["dong8"] = grid.node.map(d8)
    Nm = grid.node.map(sm.n)
    big = Nm >= THR
    dong_ok = grid.dong8.map(dm.n).fillna(0) > 0
    srcv = np.select([big & (grid.n > 0), big, dong_ok], ["hour", "stop_month", "dong_month"], "city_month")
    out = pd.DataFrame({"node": grid.node, "hour": grid.hour, "d24_src": srcv, "d24_month_n": Nm.to_numpy()})
    for c in TT:
        t = c[2:]
        r_h = grid[c] / grid.n.where(grid.n > 0)
        r_s = grid.node.map(sm[c] / sm.n.where(sm.n > 0))
        r_d = grid.dong8.map(dm[c] / dm.n.where(dm.n > 0))
        r_c = cm[c] / cm.n
        out[f"w_{t}_d24"] = np.select([srcv == "hour", srcv == "stop_month", srcv == "dong_month"], [r_h, r_s, r_d], r_c)
        assert out[f"w_{t}_d24"].notna().all()
    W = b[["node", "date", "hour", "board", "exists"]].merge(
        k.rename(columns={"w_child": "w_child_kt", "w_teen": "w_teen_kt", "w_eld": "w_eld_kt", "w_child2": "w_child_kt2", "w_teen2": "w_teen_kt2",
                          "sh_pair": "kt_sh_pair", "sh_oall": "kt_sh_oall", "sh_city": "kt_sh_city"}),
        on=["node", "date", "hour"], how="left").merge(out, on=["node", "hour"], how="left")
    assert len(W) == len(b) and (W.node.to_numpy() == b.node.to_numpy()).all()
    bb = W.board.fillna(0)
    for s_ in ["hour", "stop_month", "dong_month", "city_month"]:
        m = W.d24_src == s_
        fb.append(dict(ym=ym, weight="D24", src=s_, cells=int((m & W.exists).sum()), stops=W.loc[m & W.exists, "node"].nunique(),
                       board_share=bb[m].sum() / bb.sum()))
    for s_ in ["cell", "imp_same_wd", "imp_node_hour", "imp_city", "none"]:
        m = W.kt_src == s_
        fb.append(dict(ym=ym, weight="KT", src=s_, cells=int((m & W.exists).sum()), stops=W.loc[m & W.exists, "node"].nunique(),
                       board_share=bb[m].sum() / bb.sum()))
    for c in ["kt_sh_pair", "kt_sh_oall", "kt_sh_city"]:
        fb.append(dict(ym=ym, weight="KT", src=c + " (승차 가중 평균)", cells=np.nan, stops=np.nan,
                       board_share=(W[c].fillna(0) * bb).sum() / bb[W[c].notna()].sum()))
    # 100건 미만 정류장 (그 달 exists 가 하루라도 있는 정류장 기준)
    st = W[W.exists].groupby("node").agg(board=("board", "sum"))
    st["N"] = st.index.map(sm.n)
    st["src"] = np.where(st.N >= THR, "N>=100", "N<100")
    st["dong_zero"] = (st.N < THR) & ~st.index.map(sm.dong8).isin(dm.index[dm.n > 0])
    for g_, gg in st.groupby("src"):
        lt.append(dict(ym=ym, group=g_, stops=len(gg), stops_N0=int((gg.N == 0).sum()), board_share=gg.board.sum() / st.board.sum(),
                       stops_city_fallback=int(gg.dong_zero.sum())))
    lt.append(dict(ym=ym, group="all", stops=len(st), stops_N0=int((st.N == 0).sum()), board_share=1.0, stops_city_fallback=int(st.dong_zero.sum())))
    W = W.drop(columns=["board", "exists"])
    # 12/7 추정은 가중치를 float32 로 저장했으나, 계산 추적(1e-6 대조)을 위해 float64 그대로 저장
    write_parquet_drive(W, f"weights_{ym}.parquet")
    print(ym, "weights", W.shape, flush=True)
    print(pd.DataFrame([x for x in lt if x["ym"] == ym]).to_string(index=False), flush=True)
    del W, b, k

for name, df in [("f04_fallback.csv", pd.DataFrame(fb)), ("f04_lt100.csv", pd.DataFrame(lt))]:
    f = TAB / name
    if f.exists():
        old = pd.read_csv(f, dtype={"ym": str})
        df = pd.concat([old[~old.ym.isin(df.ym)], df])
    save_tab(df, name)
print(pd.DataFrame(fb).to_string(index=False))
