"""s10 - 검증 4. TOPIS 자료(Drive data1/transit_od, 폴더 ID 1ZoORha8_7zX6sV7MyOx6YsnMUEwyHxfp) 와 D25 비교.

(1) 노선별OD: Drive 에 달별 3일(총 12일)뿐 -> 사용자 지시 B-1 에 따라 같은 날짜끼리만 정류장별 비교.
    승차 ARS(5자리 문자열) 별 승객수 합 vs D25 board(그 날, 정류장 합). ARS -> NODE 는 stops_union 의 그 달 ars_YYYYMM, 없으면 대표 ars.
    2024-08-20 은 D25 원자료 값(zip 에서 다시 합산)과 보간값(board, D16 기반) 둘 다 비교.
(2) 수단OD: 31일 x 4개월 전부. 열 의미를 값으로 확인(총 = 지하철 + 버스). 출발 구·동 이름 -> dong8 (stops_union 의 그 달 gu_nm·dong_nm)
    버스 열 월합 vs D25 dong8별 board 월합.
파일은 Drive 마운트에서 순차로 읽는다(작은 CSV). D25 2024-08 zip 은 임시 폴더에 한 파일 복사 후 삭제.
출력: tables/s10_route_dates.csv, s10_route_stop.csv, s10_route_city.csv, s10_route_only.csv, s10_mode_check.csv, s10_mode_dong.csv, s10_mode_unmatched.csv
"""
import sys, zipfile, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

TOD = DATA1 / "transit_od"
U = load_stops()
KO = "월화수목금토일"

# ---- (1) 노선별OD
rows, dates, only = [], [], []
for ym in MS:
    files = sorted(glob.glob(str(TOD / f"transit_od_{ym}/노선별/노선별OD/노선별OD_*.csv")))
    b = pd.read_parquet(OUTD / f"board_{ym}.parquet", columns=["node", "date", "board", "exists"])
    ars_m = U.set_index("node")[f"ars_{ym}"].where(lambda s: s != "", U.set_index("node").ars)
    a2n = pd.Series(ars_m.index, index=ars_m.values)
    a2n = a2n[~a2n.index.duplicated()]
    for f in files:
        d = Path(f).stem[-8:]
        x = pd.read_csv(f, encoding="cp949", dtype=str, usecols=["기준일자", "승차_정류장ARS", "승객수"])
        x["승객수"] = pd.to_numeric(x["승객수"])
        g = x.groupby("승차_정류장ARS")["승객수"].sum()
        tot_all = g.sum()
        node = g.index.map(a2n)
        t = pd.DataFrame({"ars": g.index, "topis": g.to_numpy(), "node": node})
        bd = b[b.date == d].groupby("node").board.sum()
        t["d25"] = t.node.map(bd)
        dates.append(dict(ym=ym, date=d, weekday=KO[wd_of(d)], daytype=daytype_of(d), imputed=d in IMPUTED, topis_rows=len(x),
                          topis_ars=len(g), topis_total=tot_all, topis_matched=t.loc[t.node.notna(), "topis"].sum(),
                          d25_total=bd.sum(), date_label_in_file=x["기준일자"].iloc[0]))
        on = set(t.loc[t.node.notna(), "node"])
        only.append(dict(date=d, topis_only_ars=int(t.node.isna().sum()), topis_only_pax=t.loc[t.node.isna(), "topis"].sum(),
                         topis_only_ars_examples=";".join(t.loc[t.node.isna()].sort_values("topis", ascending=False).ars.head(8)),
                         d25_only_stops=int(((bd > 0) & ~bd.index.isin(on)).sum()), d25_only_pax=bd[~bd.index.isin(on)].sum()))
        t["date"] = d
        rows.append(t[t.node.notna()])
RS = pd.concat(rows)
# 2024-08-20 D25 원자료
with TempCopy(D25Z / "kscc_dx_ra_od_202408.zip") as f:
    z = zipfile.ZipFile(f)
    nm = [i.filename for i in z.infolist() if i.filename.endswith("20240820.csv")][0]
    with z.open(nm) as fh:
        x = pd.read_csv(fh, encoding="cp949", dtype={"승차_정류장/역사_ID": str}, usecols=["승차_정류장/역사_ID"] + [f"승객_수_{h:02d}시" for h in range(24)])
    z.close()
raw = x.set_index("승차_정류장/역사_ID").sum(1).groupby(level=0).sum()
RS["d25_raw"] = np.where(RS.date == "20240820", RS.node.map(raw), np.nan)
RS["ratio"] = RS.d25 / RS.topis
RS["ratio_raw"] = RS.d25_raw / RS.topis
save_tab(RS, "s10_route_stop.csv")
DT = pd.DataFrame(dates)
DT["d25_over_topis_matched"] = DT.apply(lambda r: RS[RS.date == r.date].d25.sum() / r.topis_matched, axis=1)
DT["d25raw_over_topis_matched"] = DT.apply(lambda r: RS[RS.date == r.date].d25_raw.sum() / r.topis_matched if r.date == "20240820" else np.nan, axis=1)
DT["d25_raw_total_0820"] = np.where(DT.date == "20240820", raw[raw.index.isin(U.node)].sum(), np.nan)
save_tab(DT, "s10_route_dates.csv")
save_tab(pd.DataFrame(only), "s10_route_only.csv")
# 정류장 단위 분포
st = []
for (lab, col) in [("D25(보간값 포함)", "ratio"), ("D25 원자료(2024-08-20)", "ratio_raw")]:
    for d, g in RS.groupby("date"):
        r = g[col].dropna()
        r = r[np.isfinite(r)]
        if not len(r):
            continue
        w = g.loc[r.index, "topis"]
        st.append(dict(kind=lab, date=d, stops=len(r), p05=r.quantile(.05), p25=r.quantile(.25), p50=r.median(), p75=r.quantile(.75), p95=r.quantile(.95),
                       within5_stops=int(((r - 1).abs() <= .05).sum()), within5_pax_share=w[(r - 1).abs() <= .05].sum() / w.sum(),
                       within20_stops=int(((r - 1).abs() <= .2).sum()), within20_pax_share=w[(r - 1).abs() <= .2].sum() / w.sum()))
save_tab(pd.DataFrame(st), "s10_route_city.csv")
print(DT.to_string(index=False))
print(pd.DataFrame(st).round(3).to_string(index=False))
print(pd.DataFrame(only).to_string(index=False))

# ---- (2) 수단OD
mc, md = [], []
for ym in MS:
    files = sorted(glob.glob(str(TOD / f"transit_od_{ym}/동별/수단OD/동별_수단OD_*.csv")))
    acc = []
    for f in files:
        x = pd.read_csv(f, encoding="cp949", dtype={"기준일자": str})
        x.columns = [c.strip() for c in x.columns]
        num = ["총_승객수", "지하철_승객수", "버스_승객수"]
        for c in num:
            x[c] = pd.to_numeric(x[c], errors="coerce").fillna(0)
        mc.append(dict(ym=ym, date=Path(f).stem[-8:], rows=len(x), total=x["총_승객수"].sum(), subway=x["지하철_승객수"].sum(), bus=x["버스_승객수"].sum(),
                       rows_total_ne_sum=int((x["총_승객수"] != x["지하철_승객수"] + x["버스_승객수"]).sum())))
        acc.append(x.groupby(["출발_구", "출발_동"])["버스_승객수"].sum())
    a = pd.concat(acc).groupby(level=[0, 1]).sum().reset_index()
    nm = U[U[f"dong8_{ym}"] != ""][[f"gu_nm_{ym}", f"dong_nm_{ym}", f"dong8_{ym}"]].drop_duplicates()
    nm.columns = ["gu", "dong", "dong8"]
    norm = lambda s: s.astype(str).map(nfc).str.replace(r"[·.,\s]", "", regex=True)
    nm["key"] = norm(nm.gu) + "|" + norm(nm.dong)
    a["key"] = norm(a["출발_구"]) + "|" + norm(a["출발_동"])
    a = a.merge(nm[["key", "dong8"]].drop_duplicates("key"), on="key", how="left")
    b = pd.read_parquet(OUTD / f"board_{ym}.parquet", columns=["dong8", "board", "exists"])
    bd = b[b.exists].groupby("dong8").board.sum()
    a["d25"] = a.dong8.map(bd)
    a["ym"] = ym
    md.append(a)
MD = pd.concat(md)
save_tab(pd.DataFrame(mc), "s10_mode_check.csv")
save_tab(MD, "s10_mode_dong.csv")
save_tab(MD[MD.dong8.isna()][["ym", "출발_구", "출발_동", "버스_승객수"]], "s10_mode_unmatched.csv")
print(pd.DataFrame(mc).groupby("ym")[["rows", "total", "subway", "bus", "rows_total_ne_sum"]].sum())
for ym, g in MD.groupby("ym"):
    m = g.dropna(subset=["dong8", "d25"])
    print(ym, "동", len(g), "매칭", len(m), "버스합", g["버스_승객수"].sum(), "D25합", m.d25.sum(), "비", m.d25.sum() / m["버스_승객수"].sum(),
          "스피어만", m[["d25", "버스_승객수"]].corr(method="spearman").iloc[0, 1].round(4))
