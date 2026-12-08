"""f03 - (outputs/bus65_v8/s06_kt.py 복사 후 수정) 단계 4(1).
수정: 보간일 = 2024-08-21 만 (2024-08-20 실측), D25 는 월 폴더 일별 CSV 를 하루씩 임시 복사, D12 집계는 12/7 추정 d12/ 재사용,
      board 대조는 새 board(f01). 출력은 interim/bus65_v8_final/. 2024-08 만 다시 계산(다른 달 KT 는 바뀌지 않음).
원래 설명: 단계 4(1). KT 가중치 w_t(s,d,h) = Σ_k [n_{s->k}(d,h) / n_s(d,h)] x r^t_{o(s)->k}(m, 요일, h).

D25 서울시 정류장/역사별 수단 출발지/도착지 정보 월 zip -> 임시 폴더에 한 파일 복사(지시 A) -> 일별 CSV 하루씩 처리 -> 삭제.
  - 승차 정류장 = 연구 정류장(10,740). 하차 ID 가 연구 정류장이면 그 정류장의 그 달 dong8 -> D12 코드 k.
  - r^t: s04 D12 집계. 유형 t 건수 / tot (같은 요일·출발시).
      (o,k) 칸 tot>0 -> 그 칸 비율 [pair]
      하차가 서울 밖·결측(미태그)·지하철역·D12 에 없는 동 쌍 -> 출발 행정동 전체 비율 [oall]
      그것도 없으면 서울 전체 비율 [city]
  - 유형: child=c00+c10, teen=c15, eld=c65 (기본) / child2=0.4c00+0.6c10, teen2=0.4c10+0.8c15 (비교)
  - 보간일(2024-08-21, 2025-07-01·02): D25 를 쓰지 않고, 같은 달 같은 요일 실측일의 정류장 x 시 합산 비율
      (outputs/bus65_v6 가 쓴 q_A 의 보간일 처리 = est_v3/s04_e1_bus_p1.py) -> 없으면 정류장 x 시(전 실측일) -> 서울 요일 x 시
  - D25 재합산 승차 d25_board 와 board(v7 재사용) 칸별 대조.
출력: Drive interim/bus65_v8/kt_YYYYMM.parquet (node, date, hour, d25_board, w_child, w_teen, w_eld, w_child2, w_teen2,
                                               sh_pair, sh_oall, sh_city, kt_src)
      tables/s06_kt_class_YYYYMM.csv (하차 분류별 승차 비중), s06_kt_check.csv
사용: python3 -I -B s06_kt.py YYYYMM[,YYYYMM]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import *

U = load_stops()
HC = [f"승객_수_{h:02d}시" for h in range(24)]
BID, AID = "승차_정류장/역사_ID", "하차_정류장/역사_ID"
VAL = ["c00", "c10", "c15", "c65", "tot"]
W = {"child": {"c00": 1, "c10": 1}, "teen": {"c15": 1}, "eld": {"c65": 1},
     "child2": {"c00": 0.4, "c10": 0.6}, "teen2": {"c10": 0.4, "c15": 0.8}}
WN = list(W)


def ratios(vals):
    """vals[..., 5] (c00,c10,c15,c65,tot) -> [..., 5] 유형 비율."""
    tot = vals[..., 4]
    out = np.zeros(vals.shape[:-1] + (len(WN),))
    with np.errstate(invalid="ignore", divide="ignore"):
        for j, t in enumerate(WN):
            num = sum(wt * vals[..., VAL.index(c)] for c, wt in W[t].items())
            out[..., j] = np.where(tot > 0, num / tot, np.nan)
    return out


chk_all = []
for ym in sys.argv[1].split(","):
    t0 = time.time()
    y = ym[:4]
    dep = pd.read_parquet(OLD / f"d12/dep_{ym}.parquet")
    oall = pd.read_parquet(OLD / f"d12/oall_{ym}.parquet")
    city = pd.read_parquet(OLD / f"d12/city_{ym}.parquet")
    codes = sorted(set(oall.o) | set(dep.o) | set(dep.k))
    cid = {c: i for i, c in enumerate(codes)}
    NC = len(codes)
    # 정류장 -> D12 코드 (그 달 dong8, 없으면 같은 해 다른 달 dong8)
    other = {"202407": "202408", "202408": "202407", "202507": "202508", "202508": "202507"}[ym]
    d8 = U[f"dong8_{ym}"].where(U[f"dong8_{ym}"] != "", U[f"dong8_{other}"])
    dset = set(codes)
    stop_code = pd.Series([dong8_to_d12(x, dset) for x in d8], index=U.node)
    unmapped = U.loc[stop_code.isna().to_numpy() & (U[f"dong8_{ym}"] != "").to_numpy(), ["node", f"dong8_{ym}"]]
    nodes = U.node.to_numpy()
    nid = {n: i for i, n in enumerate(nodes)}
    NS = len(nodes)
    s_code = np.array([cid.get(c, -1) if isinstance(c, str) else -1 for c in stop_code.reindex(nodes)])
    # oall, city 비율 배열 [wd, o, h, t] / [wd, h, t]
    OA = np.full((7, NC, 24, len(VAL)), 0.0)
    OA[oall.wd.to_numpy(), oall.o.map(cid).to_numpy(), oall.hour.to_numpy()] = oall[VAL].to_numpy()
    R_OA = ratios(OA)
    CT = np.zeros((7, 24, len(VAL)))
    CT[city.wd.to_numpy(), city.hour.to_numpy()] = city[VAL].to_numpy()
    R_CT = ratios(CT)
    assert not np.isnan(R_CT).any()

    days = month_days(ym)
    obs = [d for d in days if d not in IMPUTED]
    order = sorted(obs, key=wd_of)
    res, cls_rows = {}, []
    cur_wd, PAIR = None, None
    FILES = d25_files(ym)
    assert sorted(FILES) == sorted(obs), set(FILES) ^ set(obs)
    if True:
        for d in order:
            wd = wd_of(d)
            if wd != cur_wd:
                PAIR = None
                g = dep[dep.wd == wd]
                PAIR = np.zeros((NC, NC, 24, len(VAL)), dtype=np.float32)
                PAIR[g.o.map(cid).to_numpy(), g.k.map(cid).to_numpy(), g.hour.to_numpy()] = g[VAL].to_numpy(dtype=np.float32)
                cur_wd = wd
            with TempCopy(FILES[d]) as fh:
                x = pd.read_csv(fh, encoding="cp949", dtype={BID: str, AID: str, "기준_날짜": str}, usecols=["기준_날짜", BID, AID] + HC)
            assert (x["기준_날짜"] == d).all()
            x = x[x[BID].isin(nid)]
            a = np.nan_to_num(x[HC].to_numpy(dtype=np.float64))
            ri, hi = np.nonzero(a)
            pax = a[ri, hi]
            sidx = x[BID].map(nid).to_numpy()[ri]
            aid = x[AID].fillna("").to_numpy(dtype=object)[ri]
            amap = pd.Series(aid).map(nid)
            a_in = amap.notna().to_numpy()
            kc = np.full(len(aid), -1)
            kc[a_in] = s_code[amap[a_in].astype(int).to_numpy()]
            oc = s_code[sidx]
            # 분류
            alen = pd.Series(aid).str.len().to_numpy()
            why = np.select([np.isin(aid, ["", "-"]), alen == 4, ~a_in, kc < 0], ["하차결측", "지하철역", "연구정류장밖(서울밖 등)", "하차동코드없음"], "정류장")
            ok = (oc >= 0) & (kc >= 0)
            vals_pair = np.zeros((len(pax), len(VAL)), dtype=np.float32)
            vals_pair[ok] = PAIR[oc[ok], kc[ok], hi[ok]]
            r = ratios(vals_pair.astype(np.float64))
            use_pair = ok & (vals_pair[:, 4] > 0)
            r_oa = np.full_like(r, np.nan)
            okc = oc >= 0
            r_oa[okc] = R_OA[wd, oc[okc], hi[okc]]
            use_oa = ~use_pair & ~np.isnan(r_oa[:, 0])
            use_ct = ~use_pair & ~use_oa
            rr = np.where(use_pair[:, None], r, np.where(use_oa[:, None], r_oa, R_CT[wd, hi]))
            # 칸 합산
            key = sidx * 24 + hi
            bc = lambda wt: np.bincount(key, weights=wt, minlength=NS * 24)
            agg = np.column_stack([bc(pax), bc(pax * use_pair), bc(pax * use_oa), bc(pax * use_ct)] + [bc(pax * rr[:, j]) for j in range(len(WN))])
            res[d] = agg
            c = pd.DataFrame({"why": why, "cls": np.select([use_pair, use_oa], ["pair", "oall"], "city"), "pax": pax}).groupby(["why", "cls"]).pax.sum().reset_index()
            c["date"] = d
            cls_rows.append(c)
            print(ym, d, f"{time.time() - t0:.0f}s", flush=True)
    del PAIR
    # 보간일: 같은 요일 실측일 합산 비율
    stackd = {d: res[d] for d in obs}
    pooled_wd = {}
    for wd in range(7):
        ds = [d for d in obs if wd_of(d) == wd]
        pooled_wd[wd] = sum(stackd[d] for d in ds) if ds else None
    pooled_all = sum(stackd[d] for d in obs)
    frames = []
    for d in days:
        if d in res:
            agg = res[d]
            n = agg[:, 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                w = agg[:, 4:] / n[:, None]
                sh = agg[:, 1:4] / n[:, None]
            src = np.where(n > 0, "cell", "none")
        else:
            wd = wd_of(d)
            pw, pa = pooled_wd[wd], pooled_all
            with np.errstate(invalid="ignore", divide="ignore"):
                w1 = pw[:, 4:] / pw[:, [0]]
                w2 = pa[:, 4:] / pa[:, [0]]
                sh = pw[:, 1:4] / pw[:, [0]]
            w3 = np.tile(R_CT[wd], (NS, 1))
            lv1, lv2 = pw[:, 0] > 0, pa[:, 0] > 0
            w = np.where(lv1[:, None], w1, np.where(lv2[:, None], w2, w3))
            src = np.where(lv1, "imp_same_wd", np.where(lv2, "imp_node_hour", "imp_city"))
            n = np.full(NS * 24, np.nan)
        fr = pd.DataFrame({"node": np.repeat(nodes, 24), "date": d, "hour": np.tile(np.arange(24, dtype=np.int8), NS), "d25_board": n,
                           **{f"w_{t}": w[:, j] for j, t in enumerate(WN)},
                           "sh_pair": sh[:, 0], "sh_oall": sh[:, 1], "sh_city": sh[:, 2], "kt_src": src})
        frames.append(fr)
    K = pd.concat(frames, ignore_index=True)
    # board 대조 (v7 재사용 board vs D25 재합산)
    b = pd.read_parquet(src(f"board_{ym}.parquet"), columns=["node", "date", "hour", "exists", "board", "imputed"])
    m = b.merge(K[["node", "date", "hour", "d25_board", "kt_src"]], on=["node", "date", "hour"])
    obs_m = m[~m.imputed]
    dif = (obs_m.board.fillna(0) - obs_m.d25_board.fillna(0)).abs()
    chk = dict(ym=ym, obs_cells=len(obs_m), board_v7_obs=obs_m.board.sum(), d25_obs=obs_m.d25_board.sum(), cell_absdiff_max=dif.max(),
               cells_diff_gt_0=int((dif > 0).sum()), d25_board_where_exists_false=obs_m.loc[~obs_m.exists, "d25_board"].sum(),
               board_pos_no_w=int(((m.board > 0) & m.kt_src.eq("none")).sum()),
               unmapped_stops=len(unmapped), unmapped_list=";".join(unmapped.node + ":" + unmapped[f"dong8_{ym}"]),
               d12_codes=NC, sec=round(time.time() - t0))
    for s_ in ["cell", "imp_same_wd", "imp_node_hour", "imp_city", "none"]:
        chk[f"board_src_{s_}"] = m.loc[m.kt_src == s_, "board"].sum()
    chk_all.append(chk)
    print(chk, flush=True)
    write_parquet_drive(K.drop(columns=[]), f"kt_{ym}.parquet")
    CL = pd.concat(cls_rows)
    save_tab(CL, f"f03_kt_class_{ym}.csv")
    del K, res, stackd, frames, m, b

f = TAB / "f03_kt_check.csv"
df = pd.DataFrame(chk_all)
if f.exists():
    old = pd.read_csv(f, dtype={"ym": str})
    df = pd.concat([old[~old.ym.isin(df.ym)], df])
save_tab(df, "f03_kt_check.csv")
