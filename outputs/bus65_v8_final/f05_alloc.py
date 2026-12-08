"""f05 - 단계 5 다시 계산 (outputs/bus65_v8/s08_alloc.py 를 바탕으로 수정).

버전별 가중치 (12/7 추정과 같음)
  kt : 어린이·청소년 KT 기본 구간, 경로 KT 65+, 장애인 D24
  d24: 어린이·청소년·장애인 D24, 경로 KT 65+
  kt2: 어린이·청소년 KT 비교 구간, 경로 KT 65+, 장애인 D24
  (비교) flat: kt 와 같고 장애인 가중치 1 -> n_dis_flat 만 저장
기본 계산: a_t(s,d,h) = A_t(d,h) x B w_t / Σ_s' B w_t,  일반 = B - Σ_4 a_t
  Σ_s' B w_t = 0 이고 A_t > 0 인 (d,h) 는 가중치 1(B 비례)
일반 음수 칸이 버전 안(4개월)에 하나라도 있으면 그 버전 전체를 IPF 로 다시 계산 (12/7 추정과 같음):
  날짜 x 시간대마다 정류장 x 5유형 표, 출발값 B x w_t (일반 B), 행 합 B(s,d,h), 열 합 A_t(d,h)·서울 전체 일반.
  열 맞춤 -> 행 맞춤 반복. 마지막은 행 맞춤.
  [12/7 과 다른 점] 수렴 기준: 열 상대 오차 < 1e-10 (12/7: 1e-8), 최대 3,000회. 계산 추적(1e-6 대조)을 위해 더 엄격히 함.
  누적 계수: 최종값 = 출발값 x 행 계수(s,d,h) x 열 계수(t,d,h)  (행·열 맞춤 배수를 곱해 쌓은 값)
바뀐 점: d24m 비교 버전 없음, est 에 topis_daily_avg 열 없음.
출력: Drive interim/bus65_v8_final/est_YYYYMM.parquet
        ars, node, dong8, date, hour, daytype, is_holiday, exists, imputed, board, n_{gen,child,teen,eld,dis}_{kt,d24,kt2}, n_dis_flat
      Drive interim/bus65_v8_final/ktbasic_YYYYMM.parquet  버전 kt 기본 계산값 n_*_kt_basic, IPF 행 계수 row_coef (점검 2)·계산 추적용)
      tables/f05_colcoef_kt_YYYYMM.csv (버전 kt IPF 열 계수), f05_neg.csv, f05_ipf_log.csv, f05_dh_YYYYMM.csv, f05_stopmonth_YYYYMM.csv,
             f05_stop1416_YYYYMM.csv
사용: python3 -I -B f05_alloc.py 202407,202408,202507,202508
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

U = load_stops()
NODES = U.node.to_numpy()
NS = len(NODES)
TY = ["child", "teen", "eld", "dis"]
VW = {"kt": {"child": "w_child_kt", "teen": "w_teen_kt", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "d24": {"child": "w_child_d24", "teen": "w_teen_d24", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "kt2": {"child": "w_child_kt2", "teen": "w_teen_kt2", "eld": "w_eld_kt", "dis": "w_dis_d24"},
      "flat": {"child": "w_child_kt", "teen": "w_teen_kt", "eld": "w_eld_kt", "dis": None}}
BASE_OF = {"kt": "kt", "d24": "d24", "kt2": "kt2", "flat": "kt"}
TOL = 1e-10


def load(ym):
    b = pd.read_parquet(src(f"board_{ym}.parquet"))
    w = pd.read_parquet(NEW / f"weights_{ym}.parquet")
    days = month_days(ym)
    nd = len(days)
    assert (b.node.to_numpy() == np.repeat(NODES, nd * 24)).all() and (w.node.to_numpy() == b.node.to_numpy()).all()
    assert (w.date.to_numpy() == b.date.to_numpy()).all() and (w.hour.to_numpy() == b.hour.to_numpy()).all()
    arr = lambda s: np.ascontiguousarray(s.to_numpy(dtype=np.float64).reshape(NS, nd, 24).transpose(1, 2, 0))
    B = arr(b.board.fillna(0))
    Wd = {c: np.nan_to_num(arr(w[c])) for c in w.columns if c.startswith("w_")}
    A = pd.read_csv(TAB / f"f02_A_{ym}.csv", dtype={"date": str})
    assert list(A.date.unique()) == days
    At = {t: A[f"A_{t}"].to_numpy().reshape(nd, 24) for t in TY}
    At["gen"] = A.gen_city.to_numpy().reshape(nd, 24)
    assert np.allclose(B.sum(2), A.sumB.to_numpy().reshape(nd, 24))
    return b, w, B, Wd, At, days


def start(B, Wd, At, ver):
    M = np.empty(B.shape + (5,))
    nzero = 0
    for j, t in enumerate(TY):
        c = VW[ver][t]
        M[..., j] = B * (Wd[c] if c else 1.0)
        z = (M[..., j].sum(2) <= 0) & (At[t] > 0)
        nzero += int(z.sum())
        if z.any():
            M[..., j][z] = B[z]
    M[..., 4] = B
    return M, nzero


def basic(B, Wd, At, ver):
    M, nzero = start(B, Wd, At, ver)
    out = {}
    for j, t in enumerate(TY):
        den = M[..., j].sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(den[..., None] > 0, At[t][..., None] * M[..., j] / den[..., None], 0.0)
    out["gen"] = B - sum(out[t] for t in TY)
    return out, nzero


def ipf(B, Wd, At, ver, log):
    M, _ = start(B, Wd, At, ver)
    M0 = M.copy()
    T = np.stack([At[t] for t in TY] + [At["gen"]], axis=-1)  # (nd,24,5)
    RC = np.ones(B.shape)
    CC = np.ones(T.shape)
    for it in range(1, 3001):
        cs = M.sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(cs > 0, T / cs, 0.0)
            M *= f[:, :, None, :]
            CC *= f
            rs = M.sum(3)
            g = np.where(rs > 0, B / rs, 0.0)
            M *= g[..., None]
            RC *= g
        err = np.abs(M.sum(2) - T) / np.maximum(T, 1.0)
        if err.max() < TOL:
            break
    prod_err = float(np.abs(M0 * RC[..., None] * CC[:, :, None, :] - M).max())
    log.append(dict(version=ver, iterations=it, col_relerr_max=float(err.max()), col_abserr_max=float(np.abs(M.sum(2) - T).max()),
                    row_abserr_max=float(np.abs(M.sum(3) - B).max()), coef_product_absdiff_max=prod_err))
    return {t: M[..., j] for j, t in enumerate(TY + ["gen"])}, RC, CC


months = sys.argv[1].split(",")
negs = []
for ym in months:
    b, w, B, Wd, At, days = load(ym)
    for ver in ["kt", "d24", "kt2", "flat"]:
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

LOG = []
flat = lambda a: a.transpose(2, 0, 1).reshape(-1)
for ym in months:
    t0 = time.time()
    b, w, B, Wd, At, days = load(ym)
    nd = len(days)
    res, coef = {}, {}
    for ver in ["kt", "d24", "kt2", "flat"]:
        lg = []
        if use_ipf[BASE_OF[ver]]:
            res[ver], RC, CC = ipf(B, Wd, At, ver, lg)
            if ver == "kt":
                coef = dict(RC=RC, CC=CC)
        else:
            res[ver] = basic(B, Wd, At, ver)[0]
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
        if fin["final_neg_cells"] or any(fin[f"type_neg_cells_{t}"] for t in TY):
            sys.exit(f"중단 조건: 최종 결과 음수 칸 {ym} {ver}")
    ex = b.exists.to_numpy()
    E = pd.DataFrame({"ars": b.ars, "node": b.node, "dong8": b.dong8, "date": b.date, "hour": b.hour.astype(np.int8)})
    E["daytype"] = E.date.map({d: daytype_of(d) for d in days})
    E["is_holiday"] = E.date.isin(HOLI)
    E["exists"] = ex
    E["imputed"] = b.imputed
    E["board"] = b.board
    for ver in ["kt", "d24", "kt2"]:
        for t in ["gen"] + TY:
            E[f"n_{t}_{ver}"] = np.where(ex, flat(res[ver][t]), np.nan)
    E["n_dis_flat"] = np.where(ex, flat(res["flat"]["dis"]), np.nan)
    write_parquet_drive(E, f"est_{ym}.parquet")
    # 버전 kt 기본 계산값 + IPF 계수
    bo, _ = basic(B, Wd, At, "kt")
    KB = pd.DataFrame({"node": b.node, "date": b.date, "hour": b.hour.astype(np.int8)})
    for t in ["gen"] + TY:
        KB[f"n_{t}_kt_basic"] = np.where(ex, flat(bo[t]), np.nan)
    if coef:
        KB["row_coef"] = flat(coef["RC"])
        CCd = pd.DataFrame({"date": np.repeat(days, 24), "hour": np.tile(np.arange(24), nd)})
        for j, t in enumerate(TY + ["gen"]):
            CCd[f"col_coef_{t}"] = coef["CC"][..., j].reshape(-1)
        save_tab(CCd, f"f05_colcoef_kt_{ym}.csv")
    write_parquet_drive(KB, f"ktbasic_{ym}.parquet")
    # 집계 표
    cols = [f"n_{t}_{v}" for v in ["kt", "d24", "kt2"] for t in ["gen"] + TY] + ["n_dis_flat"]
    E2 = E[["node", "date", "hour", "board"] + cols].join(KB[[f"n_{t}_kt_basic" for t in ["gen"] + TY]])
    acol = ["board"] + cols + [f"n_{t}_kt_basic" for t in ["gen"] + TY]
    save_tab(E2.groupby(["date", "hour"])[acol].sum().reset_index(), f"f05_dh_{ym}.csv")
    sm = E2.groupby("node")[acol].sum()
    sm["exists_days"] = E[E.exists].groupby("node").date.nunique()
    save_tab(sm.reset_index(), f"f05_stopmonth_{ym}.csv")
    s1 = E2[E2.hour.isin([14, 15, 16])].groupby("node")[acol].sum()
    s1["exists_days"] = sm.exists_days
    save_tab(s1.reset_index(), f"f05_stop1416_{ym}.csv")
    print(ym, "saved", f"{time.time() - t0:.0f}s", flush=True)
    del E, E2, KB, res, B, Wd, b, w

save_tab(N, "f05_neg.csv")
save_tab(pd.DataFrame(LOG), "f05_ipf_log.csv")
print(pd.DataFrame(LOG).T.to_string())
