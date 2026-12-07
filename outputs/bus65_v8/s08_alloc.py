"""s08 - 단계 5. 정류장 배분과 출력 est_YYYYMM.parquet.

버전별 가중치
  kt : 어린이·청소년 KT 기본 구간, 경로 KT 65+, 장애인 D24
  d24: 어린이·청소년·장애인 D24, 경로 KT 65+
  kt2: 어린이·청소년 KT 비교 구간, 경로 KT 65+, 장애인 D24
  (비교) flat: kt 와 같고 장애인 가중치 1 -> n_dis_flat 만 저장
  (비교) d24m: d24 와 같고 D24 가중치를 시간대 구분 없는 월 비율로 -> 정류장 x 월 합만 저장(검증 5)
기본 계산: a_t(s,d,h) = A_t(d,h) x B w_t / Σ_s' B w_t,  일반 = B - Σ_4 a_t
  Σ_s' B w_t = 0 이고 A_t > 0 인 (d,h) 는 가중치 1(B 비례)로 둔다(칸 수 보고).
일반 음수 칸이 버전 안(인자로 준 모든 달)에 하나라도 있으면 그 버전 전체를 IPF 로 다시 계산:
  날짜 x 시간대마다 정류장 x 5유형 표, 출발값 B x w_t (일반 1), 행 합 B(s,d,h), 열 합 A_t(d,h)·서울 전체 일반.
  열 상대 오차 < 1e-8 또는 최대 3,000회, 마지막은 행 맞춤(정류장 5유형 합 = board 정확히).
exists False 칸은 모든 추정값 NaN. topis_daily_avg 는 NaN (노선별OD 달별 3일뿐, 사용자 지시 B-3).
출력: Drive interim/bus65_v8/est_YYYYMM.parquet
      tables/s08_neg.csv, s08_ipf_log.csv, s08_dh_YYYYMM.csv, s08_stopmonth_YYYYMM.csv, s08_stop1416_YYYYMM.csv, s08_wcheck_YYYYMM.csv
사용: python3 -I -B s08_alloc.py YYYYMM[,YYYYMM]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

U = load_stops()
NODES = U.node.to_numpy()
NS = len(NODES)
TY = ["child", "teen", "eld", "dis"]
VW = {"kt": {"child": "w_child_kt", "teen": "w_teen_kt", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "d24": {"child": "w_child_d24", "teen": "w_teen_d24", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "kt2": {"child": "w_child_kt2", "teen": "w_teen_kt2", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "flat": {"child": "w_child_kt", "teen": "w_teen_kt", "eld": "w_eld_kt", "dis": None},
      "d24m": {"child": "w_child_d24m", "teen": "w_teen_d24m", "eld": "w_eld_kt", "dis": "w_dis_d24m"}}
BASE_OF = {"kt": "kt", "d24": "d24", "kt2": "kt2", "flat": "kt", "d24m": "d24"}  # IPF 여부를 따르는 버전


def load(ym):
    b = pd.read_parquet(OUTD / f"board_{ym}.parquet")
    w = pd.read_parquet(OUTD / f"weights_{ym}.parquet")
    days = month_days(ym)
    nd = len(days)
    assert (b.node.to_numpy() == np.repeat(NODES, nd * 24)).all() and (w.node.to_numpy() == b.node.to_numpy()).all()
    assert (w.date.to_numpy() == b.date.to_numpy()).all() and (w.hour.to_numpy() == b.hour.to_numpy()).all()
    arr = lambda s: np.ascontiguousarray(s.to_numpy(dtype=np.float64).reshape(NS, nd, 24).transpose(1, 2, 0))
    B = arr(b.board.fillna(0))
    Wd = {c: np.nan_to_num(arr(w[c])) for c in w.columns if c.startswith("w_")}
    A = pd.read_csv(TAB / f"s03_A_{ym}.csv", dtype={"date": str})
    assert list(A.date.unique()) == days
    At = {t: A[f"A_{t}"].to_numpy().reshape(nd, 24) for t in TY}
    At["gen"] = A.gen_city.to_numpy().reshape(nd, 24)
    assert np.allclose(B.sum(2), A.sumB.to_numpy().reshape(nd, 24))
    return b, w, B, Wd, At, days


def basic(B, Wd, At, ver):
    out, nzero = {}, 0
    for t in TY:
        c = VW[ver][t]
        BW = B * (Wd[c] if c else 1.0)
        den = BW.sum(2)
        z = (den <= 0) & (At[t] > 0)
        nzero += int(z.sum())
        if z.any():
            BW[z] = B[z]
            den = BW.sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(den[..., None] > 0, At[t][..., None] * BW / den[..., None], 0.0)
    out["gen"] = B - sum(out[t] for t in TY)
    return out, nzero


def ipf(B, Wd, At, ver, log):
    M = np.empty(B.shape + (5,))
    for j, t in enumerate(TY):
        c = VW[ver][t]
        M[..., j] = B * (Wd[c] if c else 1.0)
        z = (M[..., j].sum(2) <= 0) & (At[t] > 0)
        if z.any():
            M[..., j][z] = B[z]
    M[..., 4] = B
    T = np.stack([At[t] for t in TY] + [At["gen"]], axis=-1)  # (nd,24,5)
    for it in range(1, 3001):
        cs = M.sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            M *= np.where(cs > 0, T / cs, 0.0)[:, :, None, :]
            rs = M.sum(3)
            M *= np.where(rs > 0, B / rs, 0.0)[..., None]
        err = np.abs(M.sum(2) - T) / np.maximum(T, 1.0)
        if err.max() < 1e-8:
            break
    log.append(dict(version=ver, iterations=it, col_relerr_max=float(err.max()), col_abserr_max=float(np.abs(M.sum(2) - T).max()),
                    row_abserr_max=float(np.abs(M.sum(3) - B).max())))
    return {t: M[..., j] for j, t in enumerate(TY + ["gen"])}


months = sys.argv[1].split(",")
# ---- 1차: 기본 계산으로 음수 확인 (모든 달)
negs = []
for ym in months:
    b, w, B, Wd, At, days = load(ym)
    for ver in ["kt", "d24", "kt2", "flat", "d24m"]:
        o, nz = basic(B, Wd, At, ver)
        g = o["gen"]
        neg = g < -1e-9
        idx = np.argwhere(neg)
        worst = sorted(((g[tuple(i)], NODES[i[2]], days[i[0]], int(i[1])) for i in idx), key=lambda x: x[0])[:5]
        negs.append(dict(ym=ym, version=ver, neg_cells=int(neg.sum()), neg_min=float(g.min()), neg_sum=float(g[neg].sum()),
                         neg_stops=len(set(NODES[i[2]] for i in idx)), zero_den_dh=nz,
                         worst=";".join(f"{n}/{d}/{h}h:{v:.2f}" for v, n, d, h in worst)))
        print(negs[-1], flush=True)
    del b, w, B, Wd
N = pd.DataFrame(negs)
use_ipf = {v: bool(N[N.version == v].neg_cells.sum() > 0) for v in ["kt", "d24", "kt2"]}
N["ipf_applied"] = N.version.map(lambda v: use_ipf[BASE_OF[v]])
print("IPF 사용:", use_ipf, flush=True)

# ---- 2차: 최종 계산과 저장
LOG = []
for ym in months:
    t0 = time.time()
    b, w, B, Wd, At, days = load(ym)
    nd = len(days)
    res = {}
    for ver in ["kt", "d24", "kt2", "flat", "d24m"]:
        lg = []
        res[ver] = ipf(B, Wd, At, ver, lg) if use_ipf[BASE_OF[ver]] else basic(B, Wd, At, ver)[0]
        tot = sum(res[ver][t] for t in TY + ["gen"])
        fin = dict(ym=ym, version=ver, method="IPF" if use_ipf[BASE_OF[ver]] else "basic",
                   cell_sum_minus_board_absmax=float(np.abs(tot - B).max()), final_neg_cells=int((res[ver]["gen"] < -1e-9).sum()),
                   final_gen_min=float(res[ver]["gen"].min()), **{f"type_neg_cells_{t}": int((res[ver][t] < -1e-9).sum()) for t in TY})
        for t in TY + ["gen"]:
            fin[f"dh_absdiff_max_{t}"] = float(np.abs(res[ver][t].sum(2) - At[t]).max())
        for x in lg:
            fin.update({f"ipf_{k}": v for k, v in x.items() if k != "version"})
        LOG.append(fin)
        print(ym, ver, "done", f"{time.time() - t0:.0f}s", lg, flush=True)
    flat = lambda a: a.transpose(2, 0, 1).reshape(-1)
    ex = b.exists.to_numpy()
    E = pd.DataFrame({"ars": b.ars, "node": b.node, "dong8": b.dong8.where(ex, b.dong8), "date": b.date, "hour": b.hour.astype(np.int8)})
    E["daytype"] = E.date.map({d: daytype_of(d) for d in days})
    E["is_holiday"] = E.date.isin(HOLI)
    E["exists"] = ex
    E["imputed"] = b.imputed
    E["board"] = b.board
    E["topis_daily_avg"] = np.nan
    for ver in ["kt", "d24", "kt2"]:
        for t in ["gen"] + TY:
            v = flat(res[ver][t])
            E[f"n_{t}_{ver}"] = np.where(ex, v, np.nan)
    E["n_dis_flat"] = np.where(ex, flat(res["flat"]["dis"]), np.nan)
    write_parquet_drive(E, f"est_{ym}.parquet")
    # ---- 집계
    cols = [f"n_{t}_{v}" for v in ["kt", "d24", "kt2"] for t in ["gen"] + TY] + ["n_dis_flat"]
    E2 = E[["node", "date", "hour", "board"] + cols].copy()
    for t in ["child", "teen", "dis"]:
        E2[f"n_{t}_d24m"] = np.where(ex, flat(res["d24m"][t]), np.nan)
    acol = ["board"] + cols + ["n_child_d24m", "n_teen_d24m", "n_dis_d24m"]
    save_tab(E2.groupby(["date", "hour"])[acol].sum().reset_index(), f"s08_dh_{ym}.csv")
    sm = E2.groupby("node")[acol].sum()
    sm["exists_days"] = E[E.exists].groupby("node").date.nunique()
    save_tab(sm.reset_index(), f"s08_stopmonth_{ym}.csv")
    s1 = E2[E2.hour.isin([14, 15, 16])].groupby("node")[acol].sum()
    s1["exists_days"] = sm.exists_days
    save_tab(s1.reset_index(), f"s08_stop1416_{ym}.csv")
    # 검증 2: 가중치만으로 계산한 서울 유형 비율 Σ B w / Σ B
    wc = []
    for c in ["w_child_kt", "w_teen_kt", "w_eld_kt", "w_child_kt2", "w_teen_kt2", "w_child_d24", "w_teen_d24", "w_dis_d24"]:
        wc.append(pd.Series((B * Wd[c]).sum(2).reshape(-1) / B.sum(2).reshape(-1), name=c))
    WC = pd.concat(wc, axis=1)
    WC.insert(0, "hour", np.tile(np.arange(24), nd))
    WC.insert(0, "date", np.repeat(days, 24))
    WC["sumB"] = B.sum(2).reshape(-1)
    save_tab(WC, f"s08_wcheck_{ym}.csv")
    print(ym, "saved", f"{time.time() - t0:.0f}s", flush=True)
    del E, E2, res, B, Wd, b, w

for name, df in [("s08_neg.csv", N), ("s08_ipf_log.csv", pd.DataFrame(LOG))]:
    f = TAB / name
    if f.exists() and len(df):
        old = pd.read_csv(f, dtype={"ym": str})
        df = pd.concat([old[~old.ym.isin(months)], df])
    save_tab(df, name)
