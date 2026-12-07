"""s07 - D30 서울시 자치구별 이용자유형별 대중교통 이용건수(OA-22365) 검증. 보정에는 쓰지 않는다.

1. 유형 비중: D30 연도별 서울 버스 유형(기타 제외 5유형 재정규화) vs s_t(2024-07·08 평일·주말·월 가중평균, 2025 참고)
   월 가중평균 = Σ_daytype 날수 x R_t / Σ_daytype 날수 x Σ_t R_t (v7 날수: 8/15 주말)
2. 구별 총승차: D25 B(s03_stop_month, dong8 앞 5자리 -> 구) 2024-07+08 합의 구 비중 vs D30 2024 자치구 버스 비중(25개 구 합으로 나눔)
3. 2023 서남권 버스 = 지하철 여부와 구 합 대조
입력: SCRATCH/d30/*.xlsx (rclone 으로 받은 임시 사본), s03_stop_month_YM.csv, v4 s02b_d24_dong_2024.csv(구 코드-이름 대조용)
출력: s07_d30_type_share.csv, s07_d30_type_trend.csv, s07_gu_compare.csv, s07_gu_summary.csv, s07_gu_code_check.csv, s07_region_check.csv
사용: python3 -I s07_d30.py <SCRATCH>
"""
import sys, glob, calendar
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

SCR = Path(sys.argv[1])
f = glob.glob(str(SCR / "d30/*.xlsx"))[0]
REG = {"도심권": "종로구 중구 용산구", "동북권": "성동구 광진구 동대문구 중랑구 성북구 강북구 도봉구 노원구",
       "서북권": "은평구 서대문구 마포구", "서남권": "양천구 강서구 구로구 금천구 영등포구 동작구 관악구", "동남권": "서초구 강남구 송파구 강동구"}

D = []
for y in ["2021", "2022", "2023", "2024"]:
    x = pd.read_excel(f, sheet_name=y, header=None)
    x = x.iloc[3:, :7]
    x.columns = ["g1", "g2", "g3", "소계", "버스", "지하철", "택시"]
    x = x[x.g3.notna() & (x.g3.astype(str).str.strip() != "")]
    x["g2"] = x.g2.replace("", np.nan).ffill()
    x["year"] = y
    D.append(x)
D = pd.concat(D)
for c in ["소계", "버스", "지하철", "택시"]:
    D[c] = pd.to_numeric(D[c].replace("-", 0), errors="coerce")
D["g2"] = D.g2.astype(str).str.replace(r"\d\)", "", regex=True)

# ---- 1. 유형 비중
ty = D[D.g2 == "유형별"].pivot_table(index="g3", columns="year", values="버스")
trend = ty.reindex(TYPES + ["기타"])
tr = pd.DataFrame({"type": trend.index})
for y in trend.columns:
    tr[f"{y}_버스건수"] = trend[y].to_numpy()
    tr[f"{y}_비중6유형"] = (trend[y] / trend[y].sum()).to_numpy()
    tr[f"{y}_비중5유형"] = (trend[y] / trend[y].loc[TYPES].sum()).to_numpy()
tr.loc[tr.type == "기타", [c for c in tr.columns if c.endswith("5유형")]] = np.nan
tr.to_csv(OUT / "s07_d30_type_trend.csv", index=False, encoding="utf-8-sig")

S = s_t()
nd = {}
for m in MS:
    y, mo = int(m[:4]), int(m[4:])
    dd = pd.Series([f"{m}{k:02d}" for k in range(1, calendar.monthrange(y, mo)[1] + 1)])
    dt = pd.Series(daytype(dd))
    nd[m] = dt.value_counts().to_dict()
rows = []
for m in MS:
    for dt in ["평일", "주말"]:
        for t in TYPES:
            rows.append(dict(기준=f"{m} {dt}", type=t, share=S[(S.ym == m) & (S.daytype == dt) & (S.type == t)].s.iloc[0]))
    Rm = S[S.ym == m].assign(n=lambda z: z.daytype.map(nd[m]))
    Rm["Rn"] = Rm.R * Rm.n
    sh = Rm.groupby("type").Rn.sum() / Rm.Rn.sum()
    for t in TYPES:
        rows.append(dict(기준=f"{m} 월 가중", type=t, share=sh[t]))
# 2024-07·08 두 달 합
R2 = pd.concat([S[S.ym == m].assign(n=lambda z, m=m: z.daytype.map(nd[m])) for m in ["202407", "202408"]])
R2["Rn"] = R2.R * R2.n
sh2 = R2.groupby("type").Rn.sum() / R2.Rn.sum()
for t in TYPES:
    rows.append(dict(기준="2024-07·08 합", type=t, share=sh2[t]))
for y in ["2021", "2022", "2023", "2024"]:
    for t in TYPES:
        rows.append(dict(기준=f"D30 {y} 연간", type=t, share=trend.loc[t, y] / trend.loc[TYPES, y].sum()))
T = pd.DataFrame(rows).pivot_table(index="기준", columns="type", values="share", sort=False)[TYPES].reset_index()
d30 = T.set_index("기준").loc["D30 2024 연간"]
for t in TYPES:
    T[f"{t}_÷D30_2024"] = T[t] / d30[t]
T.to_csv(OUT / "s07_d30_type_share.csv", index=False, encoding="utf-8-sig")

# ---- 2. 구 코드 대조
nt = pd.read_csv(ROOT / "outputs/bus65_v4/s02b_d24_dong_2024.csv", dtype={"dong8": str})
nt["gu5"] = nt.dong8.str[:5]
gc = nt.groupby("gu5").gu.agg(lambda s: ",".join(sorted(set(s)))).reset_index()
gc["s00_GU"] = gc.gu5.map(GU)
gc["n_dong"] = gc.gu5.map(nt.gu5.value_counts())
gc["match"] = gc.gu == gc.s00_GU
gc.to_csv(OUT / "s07_gu_code_check.csv", index=False, encoding="utf-8-sig")
assert gc.match.all() and len(gc) == 25, "구 코드 대응표 불일치 - 중단"

# ---- 2. 구별 총승차
sm = pd.concat([pd.read_csv(OUT / f"s03_stop_month_{m}.csv", dtype={"node": str, "ars": str, "dong8": str}).assign(ym=m) for m in MS])
sm["gu"] = sm.dong8.str[:5].map(GU)
unl = sm.groupby("ym").apply(lambda g: pd.Series(dict(stops=g.node.nunique(), stops_unlinked=int(g.gu.isna().sum()),
                                                      board=g.board.sum(), board_unlinked=g.loc[g.gu.isna(), "board"].sum())), include_groups=False)
unl["board_unlinked_pct"] = 100 * unl.board_unlinked / unl.board
unlinked_list = sm[sm.gu.isna()].groupby(["node", "ars"]).board.sum().reset_index()
gb = D[(D.g2 == "지역소분류") & (D.year == "2024")].set_index("g3").버스
gb = gb / gb.sum()
out = []
for lab, ms in [("2024-07·08", ["202407", "202408"]), ("2025-07·08(참고)", ["202507", "202508"])]:
    g = sm[sm.ym.isin(ms)].groupby("gu").board.sum()
    s = g / g.sum()
    c = pd.DataFrame({"D25_B_비중": s, "D30_2024_버스_비중": gb}).reindex(list(GU.values()))
    c["차이_pp"] = 100 * (c.D25_B_비중 - c.D30_2024_버스_비중)
    c["비_D25÷D30"] = c.D25_B_비중 / c.D30_2024_버스_비중
    c["D25_B_합"] = g.reindex(c.index)
    c["기준"] = lab
    out.append(c.reset_index(names="gu"))
G = pd.concat(out)
G.to_csv(OUT / "s07_gu_compare.csv", index=False, encoding="utf-8-sig")
summ = []
for lab, g in G.groupby("기준", sort=False):
    summ.append(dict(기준=lab, 구수=len(g), spearman=spearmanr(g.D25_B_비중, g.D30_2024_버스_비중).statistic,
                     pearson=pearsonr(g.D25_B_비중, g.D30_2024_버스_비중).statistic, 최대절대차_pp=g.차이_pp.abs().max(),
                     절대차합_pp=g.차이_pp.abs().sum()))
U = pd.DataFrame(summ)
with open(OUT / "s07_gu_summary.csv", "w", encoding="utf-8-sig") as fh:
    U.to_csv(fh, index=False); fh.write("\n# 구 연결 안 된 정류장(dong8 결측)\n"); unl.to_csv(fh)
    fh.write("\n# 연결 안 된 정류장 목록(네 달 B 합)\n"); unlinked_list.to_csv(fh, index=False)

# ---- 3. 권역 대 구 합
rc = []
for y in ["2021", "2022", "2023", "2024"]:
    for r, gus in REG.items():
        for mode in ["버스", "지하철"]:
            rv = D[(D.year == y) & (D.g2 == "지역대분류") & (D.g3 == r)][mode].iloc[0]
            gs = D[(D.year == y) & (D.g2 == "지역소분류") & D.g3.isin(gus.split())][mode].sum()
            rc.append(dict(year=y, region=r, mode=mode, region_value=rv, gu_sum=gs, diff=rv - gs))
    for mode in ["버스", "지하철"]:
        rc.append(dict(year=y, region="유형별 합(서울 밖 승차 포함)", mode=mode, region_value=D[(D.year == y) & (D.g2 == "유형별")][mode].sum(),
                       gu_sum=D[(D.year == y) & (D.g2 == "지역소분류")][mode].sum(), diff=np.nan))
RC = pd.DataFrame(rc)
RC.to_csv(OUT / "s07_region_check.csv", index=False, encoding="utf-8-sig")
print(tr.round(4).to_string()); print(T.round(4).to_string()); print(gc.to_string()); print(unl.to_string())
print(G.round(4).to_string()); print(U.round(4).to_string()); print(RC[RC["diff"].abs() > 0].to_string()); print(RC[RC.region.str.startswith("유형")].to_string())
