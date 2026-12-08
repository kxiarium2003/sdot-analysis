"""f06 - 점검 1) 계산 추적표. 파이프라인 계산 함수를 쓰지 않고 원자료에서 처음부터 다시 계산해 저장값과 대조한다.

f00_common 에서는 경로 상수와 임시 복사 도구(TempCopy)만 쓴다. 계산(가중치·IPF·배분)은 모두 이 파일 안에서 따로 구현했다.
칸: (a) 22019 고속터미널 2025-08-12 15시, (b) 06014 떡전교사거리.동대문노인복지관 2025-08-12 15시,
    (c) 2025-08 월 환승 100건 미만이라 행정동 비율을 쓴 정류장 중 2025-08-12 10시 승차가 가장 많은 곳
원자료:
  - 정류장 목록: interim/bus_stop/stops_union.csv (in_study True, exclude_reason 빈칸)
  - D25 서울시 정류장/역사별 수단 출발지/도착지 정보 2025-08 일별 CSV 31개 (R_t(d) 의 ΣB(d) 와 그날 정류장별 승차·하차 정류장)
  - D12 서울 생활이동 2025-08 (interim/seoul_living_migration/seoul_living_migration_admdong/202508.parquet)
  - D24 서울시 정류장별 사용자유형별 환승 승객수 및 환승시간 정보 2025-08 zip (일별 CSV 31개)
  - 보고서 표: 12/7 추정이 PDF 에서 뽑은 표 (interim/bus65_v8/tables/s01_types, s01_pattern, s01_type_hour, s01_bus_hour)
계산: 그 날짜 x 시간대(10시, 15시)의 연구 정류장 전체에 대해 가중치·기본 계산·IPF(열 상대 오차 < 1e-14)를 다시 하고
      세 칸의 값과 IPF 누적 행 계수·열 계수를 저장값과 대조. 차이 > 1e-6 이면 중단 조건.
출력: tables/f06_trace.csv (칸 x 항목: 재계산값, 저장값, 차이, 출처), f06_trace_sources.csv
사용: python3 -I -B f06_trace.py
"""
import sys, zipfile, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from f00_common import GD, INTERIM, D12P, D24Z, OLDTAB, NEW, NEWTAB, SCR, TempCopy, d25_files, duck

YM, DAY = "202508", "20250812"
HOURS = [10, 15]
TT = ["child", "teen", "eld", "dis"]

# ---- 정류장
U = pd.read_csv(INTERIM / "bus_stop" / "stops_union.csv", dtype=str, keep_default_na=False)
U = U[(U.in_study == "True") & (U.exclude_reason == "")].reset_index(drop=True)
assert len(U) == 10740
POS = {n: i for i, n in enumerate(U.node)}
NS = len(U)

# ---- 1. D25: 월 일별 ΣB(d), 그날 칸
days = [d.strftime("%Y%m%d") for d in pd.date_range("2025-08-01", "2025-08-31")]
HC = [f"승객_수_{h:02d}시" for h in range(24)]
BID, AID = "승차_정류장/역사_ID", "하차_정류장/역사_ID"
files = d25_files(YM)
assert sorted(files) == days
sumB, DAYROWS = {}, None
for d in days:
    with TempCopy(files[d]) as f:
        x = pd.read_csv(f, encoding="cp949", dtype={BID: str, AID: str}, usecols=[BID, AID] + HC)
    x = x[x[BID].isin(POS)]
    sumB[d] = float(np.nan_to_num(x[HC].to_numpy(dtype=float)).sum())
    if d == DAY:
        DAYROWS = x.copy()
    print("D25", d, sumB[d], flush=True)
Bh = {h: np.zeros(NS) for h in HOURS}
for h in HOURS:
    g = DAYROWS.groupby(BID)[HC[h]].sum()
    Bh[h][g.index.map(POS).to_numpy()] = g.to_numpy()

# ---- 2. 보고서 표 -> R_t(m,w), π_t(h)
TY6 = ["일반", "어린이", "청소년", "경로", "장애인", "기타"]
KO = {"어린이": "child", "청소년": "teen", "경로": "eld", "장애인": "dis"}
rt = lambda n: pd.read_csv(OLDTAB / n, dtype={"ym": str})
PT = rt("s01_pattern.csv"); PT = PT[PT.ym == YM]
kk = {t: float((PT[PT.type == t].pct / 100 * PT[PT.type == t].bus_boards).sum()) for t in TY6}
TP = rt("s01_types.csv")
Tt = {t: float(TP[(TP.ym == YM) & (TP.row == "전체") & (TP.type == t) & (TP.period == "주중평균")].trips.iloc[0]) for t in TY6}
Rmw = {t: Tt[t] * kk[t] for t in TY6}
s6 = np.array([Rmw[t] for t in TY6]); s6 = s6 / s6.sum()
TH = rt("s01_type_hour.csv"); TH = TH[(TH.ym == YM) & (TH.hour >= 0)]
X = np.array([[float(TH[(TH.type == t) & (TH.hour == h)]["count"].iloc[0]) for h in range(24)] for t in TY6])
BH = rt("s01_bus_hour.csv")
eta = np.array([float(BH[(BH.ym == YM) & (BH.daytype == "주중") & (BH.hour == h)].bus.iloc[0]) for h in range(24)])
eta = eta / eta.sum()
for it in range(100000):
    X = X * (s6 / X.sum(1))[:, None]
    X = X * (eta / X.sum(0))[None, :]
    if max(abs(X.sum(1) - s6).max(), abs(X.sum(0) - eta).max()) < 1e-14:
        break
PI = {t: X[i] / X[i].sum() for i, t in enumerate(TY6)}
wkd = [d for d in days if pd.Timestamp(d).dayofweek < 5]          # 8/15(금) 은 주중
assert pd.Timestamp(DAY).dayofweek == 1
RD = {t: Rmw[t] * sumB[DAY] / np.mean([sumB[d] for d in wkd]) for t in TY6}
A = {h: {KO[t]: RD[t] * PI[t][h] for t in KO} for h in HOURS}
for h in HOURS:
    A[h]["gen"] = Bh[h].sum() - sum(A[h][t] for t in TT)

# ---- 3. D12 -> KT 비율 (화요일, 출발시 10·15)
con = duck("3GB")
with TempCopy(D12P / f"{YM}.parquet") as f:
    v = 'CASE WHEN "이동인구(합)_suppressed" THEN 3 ELSE coalesce("이동인구(합)",0) END'
    dep = f'(CAST("도착시간" AS INT) - LEAST(CAST(round(coalesce("평균 이동 시간(분)",0)/60.0) AS INT),3) + 24) % 24'
    base = f"""SELECT "출발 행정동 코드" o, "도착 행정동 코드" k, CAST("나이" AS INT) age, {v} v, {dep} hh, "요일" wd FROM read_parquet('{f}')"""
    ag = """sum(CASE WHEN age<15 THEN v ELSE 0 END) child, sum(CASE WHEN age>=15 AND age<20 THEN v ELSE 0 END) teen,
            sum(CASE WHEN age>=65 THEN v ELSE 0 END) eld, sum(v) tot"""
    so = "length(o)=7 AND o LIKE '11%'"
    sk = "length(k)=7 AND k LIKE '11%'"
    pair = con.execute(f"SELECT hh, o, k, {ag} FROM ({base}) WHERE wd='화' AND hh IN (10,15) AND {so} AND {sk} GROUP BY 1,2,3").df()
    oall = con.execute(f"SELECT hh, o, {ag} FROM ({base}) WHERE wd='화' AND hh IN (10,15) AND {so} GROUP BY 1,2").df()
    city = con.execute(f"SELECT hh, {ag} FROM ({base}) WHERE wd='화' AND hh IN (10,15) AND {so} GROUP BY 1").df()
    codes = set(con.execute(f"SELECT DISTINCT o FROM ({base}) WHERE {so} UNION SELECT DISTINCT k FROM ({base}) WHERE {so} AND {sk}").df().iloc[:, 0])
con.close()
XW = {"11160751": "1116064", "11160761": "1116072", "11170730": "1117068", "11170740": "1117068",
      "11230511": "1123074", "11250750": "1125051", "11250760": "1125052", "11250770": "1125052"}


def to_d12(d8):
    if not d8:
        return None
    if d8 in XW:
        return XW[d8]
    return d8[:7] if (d8.endswith("0") and d8[:7] in codes) else None


d8m = U.dong8_202508.where(U.dong8_202508 != "", U.dong8_202507)
SC = pd.Series([to_d12(x) for x in d8m], index=U.node)
KT = {}
for h in HOURS:
    P = pair[pair.hh == h].set_index(["o", "k"])
    O = oall[oall.hh == h].set_index("o")
    Ci = city[city.hh == h].iloc[0]
    x = DAYROWS[[BID, AID, HC[h]]].rename(columns={HC[h]: "pax"})
    x = x[x.pax.fillna(0) > 0].copy()
    x["o"] = x[BID].map(SC)
    x["k"] = x[AID].map(SC)          # 하차가 연구 정류장이 아니면 NaN
    x["src"] = "city"
    num = {t: np.full(len(x), np.nan) for t in TT[:3]}
    pk = pd.MultiIndex.from_arrays([x.o.fillna(""), x.k.fillna("")])
    pt = P.tot.reindex(pk).to_numpy()
    use_p = x.o.notna().to_numpy() & x.k.notna().to_numpy() & (np.nan_to_num(pt) > 0)
    ot = O.tot.reindex(x.o.fillna("")).to_numpy()
    use_o = ~use_p & x.o.notna().to_numpy() & (np.nan_to_num(ot) > 0)
    for t in TT[:3]:
        rp = (P[t].reindex(pk).to_numpy() / pt)
        ro = (O[t].reindex(x.o.fillna("")).to_numpy() / ot)
        rc = Ci[t] / Ci.tot
        x[f"r_{t}"] = np.where(use_p, rp, np.where(use_o, ro, rc))
    x["src"] = np.where(use_p, "pair", np.where(use_o, "oall", "city"))
    g = x.groupby(BID)
    w = pd.DataFrame({t: g.apply(lambda d, t=t: (d.pax * d[f"r_{t}"]).sum() / d.pax.sum()) for t in TT[:3]})
    for s_ in ["pair", "oall", "city"]:
        w[f"sh_{s_}"] = g.apply(lambda d, s_=s_: d.pax[d.src == s_].sum() / d.pax.sum())
    KT[h] = w.reindex(U.node)

# ---- 4. D24 (2025-08, 정류장 -> 정류장, 승차 정류장 기준) -> 새 규칙 가중치
TC = {"환승_수_합": "n", "환승_수_합_어린이": "child", "환승_수_합_청소년": "teen", "환승_수_합_장애인": "dis"}
parts = []
with TempCopy(D24Z / f"kscc_dx_trnsf_path_sum_{YM}.zip") as f:
    z = zipfile.ZipFile(f)
    names = sorted(i.filename for i in z.infolist())
    assert len(names) == 31
    for nm in names:
        with z.open(nm) as fh:
            d = pd.read_csv(fh, encoding="cp949", dtype=str, usecols=lambda c: c in set(TC) | {BID, AID, "시간대"})
        d = d[(d[BID].str.len() == 9) & (d[AID].str.len() == 9) & d[BID].isin(POS)]
        for c in TC:
            d[c] = pd.to_numeric(d[c]).fillna(0)
        parts.append(d.groupby([BID, "시간대"])[list(TC)].sum().reset_index())
    z.close()
D24 = pd.concat(parts).rename(columns=TC | {BID: "node", "시간대": "hour"})
D24["hour"] = D24.hour.astype(int)
D24 = D24.groupby(["node", "hour"])[["n", "child", "teen", "dis"]].sum()
Smon = D24.groupby(level=0).sum().reindex(U.node).fillna(0)
Smon["dong8"] = U.dong8_202508.to_numpy()
Dmon = Smon[Smon.dong8 != ""].groupby("dong8")[["n", "child", "teen", "dis"]].sum()
Cmon = Smon[["n", "child", "teen", "dis"]].sum()


def d24w(node, h, t):
    N = Smon.loc[node, "n"]
    if N >= 100:
        if (node, h) in D24.index and D24.loc[(node, h), "n"] > 0:
            return D24.loc[(node, h), t] / D24.loc[(node, h), "n"], "D24 시간대"
        return Smon.loc[node, t] / N, "정류장 한 달"
    d8 = Smon.loc[node, "dong8"]
    if d8 in Dmon.index and Dmon.loc[d8, "n"] > 0:
        return Dmon.loc[d8, t] / Dmon.loc[d8, "n"], "행정동 한 달"
    return Cmon[t] / Cmon.n, "서울 한 달"


# ---- 5. 칸 선택
ars2node = dict(zip(U.ars, U.node))
nm = dict(zip(U.node, U.stop_nm))
cand = Smon[(Smon.n < 100)].index
cand = [n for n in cand if Bh[10][POS[n]] > 0]
c_node = max(cand, key=lambda n: Bh[10][POS[n]])
CELLS = [("a", ars2node["22019"], 15), ("b", ars2node["06014"], 15), ("c", c_node, 10)]
print("칸:", [(c, n, nm[n], h) for c, n, h in CELLS], flush=True)

# ---- 6. 배분 (그 시간대 전체 정류장)
ALLOC = {}
for h in HOURS:
    B = Bh[h]
    W = np.zeros((NS, 4))
    for j, t in enumerate(TT[:3]):
        W[:, j] = np.nan_to_num(KT[h][t].to_numpy())
    W[:, 3] = [d24w(n, h, "dis")[0] for n in U.node]
    M0 = np.column_stack([B[:, None] * W, B])
    T = np.array([A[h][t] for t in TT] + [A[h]["gen"]])
    for j in range(4):
        if M0[:, j].sum() <= 0 and T[j] > 0:
            M0[:, j] = B
    sBW = M0[:, :4].sum(0)
    basic = np.column_stack([T[j] * M0[:, j] / sBW[j] for j in range(4)])
    basic = np.column_stack([basic, B - basic.sum(1)])
    M = M0.copy(); RC = np.ones(NS); CC = np.ones(5)
    for it in range(1, 20001):
        cs = M.sum(0)
        f = np.where(cs > 0, T / np.where(cs > 0, cs, 1), 0.0); M *= f; CC *= f
        rs = M.sum(1)
        g = np.where(rs > 0, B / np.where(rs > 0, rs, 1), 0.0); M *= g[:, None]; RC *= g
        if (np.abs(M.sum(0) - T) / np.maximum(T, 1)).max() < 1e-14:
            break
    ALLOC[h] = dict(B=B, W=W, sBW=sBW, basic=basic, final=M, RC=RC, CC=CC, T=T, it=it)
    print("IPF", h, it, flush=True)

# ---- 7. 저장값 읽기
cols = ["node", "hour", "board"] + [f"n_{t}_kt" for t in ["gen"] + TT] + ["n_child_d24", "n_teen_d24"]
filt = [("date", "=", DAY), ("hour", "in", HOURS)]
E = pd.read_parquet(NEW / f"est_{YM}.parquet", columns=cols, filters=filt).set_index(["node", "hour"])
WS = pd.read_parquet(NEW / f"weights_{YM}.parquet", filters=filt).set_index(["node", "hour"])
KB = pd.read_parquet(NEW / f"ktbasic_{YM}.parquet", filters=filt).set_index(["node", "hour"])
RDs = pd.read_csv(NEWTAB / f"f02_Rd_{YM}.csv", dtype={"date": str}).set_index("date").loc[DAY]
As = pd.read_csv(NEWTAB / f"f02_A_{YM}.csv", dtype={"date": str}).query("date == @DAY").set_index("hour")
CCs = pd.read_csv(NEWTAB / f"f05_colcoef_kt_{YM}.csv", dtype={"date": str}).query("date == @DAY").set_index("hour")
Bs_all = pd.read_parquet(NEW / f"est_{YM}.parquet", columns=["node", "hour", "board"], filters=filt).fillna({"board": 0})
WSa = WS.join(Bs_all.set_index(["node", "hour"]))

rows, srcs = [], []
TK = {"child": "w_child_kt", "teen": "w_teen_kt", "eld": "w_eld_kt", "dis": "w_dis_d24"}
KOR = {"gen": "일반", "child": "어린이", "teen": "청소년", "eld": "경로", "dis": "장애인"}
RK = {"child": "어린이", "teen": "청소년", "eld": "경로", "dis": "장애인"}
for cell, node, h in CELLS:
    i = POS[node]
    al = ALLOC[h]
    add = lambda item, re, st, so="": rows.append(dict(cell=cell, ars=U.ars[i], stop_nm=nm[node], date=DAY, hour=h, item=item,
                                                       recomputed=re, stored=st, absdiff=abs(re - st), source=so))
    add("B(s,d,h) 승차", al["B"][i], E.loc[(node, h), "board"], "D25 그날 파일 승객_수_HH시 합")
    for j, t in enumerate(TT):
        if t == "dis":
            wv, so = d24w(node, h, "dis")
        else:
            wv = al["W"][i, j]
            sh = KT[h].loc[node, ["sh_pair", "sh_oall", "sh_city"]].fillna(0)
            so = f"D12 동 쌍 {sh.sh_pair:.1%} / 출발 동 전체 {sh.sh_oall:.1%} / 서울 {sh.sh_city:.1%} (승차 비중)"
        add(f"w_{t} ({RK[t]})", wv, WS.loc[(node, h), TK[t]], so)
    for t in ["child", "teen"]:
        wv, so = d24w(node, h, t)
        add(f"w_{t}_d24 ({RK[t]}, 버전 d24)", wv, WS.loc[(node, h), f"w_{t}_d24"], so)
    for t in TT:
        add(f"R_t(d) {RK[t]}", RD[RK[t]], RDs[f"R_{RK[t]}"], "보고서 표 T x k x ΣB(d)/주중 평균 ΣB")
        add(f"π_t(h) {RK[t]}", PI[RK[t]][h], As.loc[h, f"pi_{t}"], "보고서 12쪽 출발값, 8쪽 시간대 비율 IPF")
        add(f"A_t(d,h) {RK[t]}", A[h][t], As.loc[h, f"A_{t}"], "R_t(d) x π_t(h)")
    add("서울 전체 일반 A_gen(d,h)", A[h]["gen"], As.loc[h, "gen_city"], "ΣB(d,h) - Σ_4 A_t")
    for j, t in enumerate(TT):
        stw = float((WSa[TK[t]].xs(h, level="hour") * WSa.board.xs(h, level="hour")).sum())
        add(f"Σ_s B·w {RK[t]}", al["sBW"][j], stw, "저장값 = 저장 가중치 x 저장 board 합")
    for j, t in enumerate(TT + ["gen"]):
        add(f"기본 계산 a_t {KOR[t]}", al["basic"][i, j], KB.loc[(node, h), f"n_{t}_kt_basic"], "A_t x B w_t / Σ_s B w_t (일반 = B - Σ_4)")
    for j, t in enumerate(TT + ["gen"]):
        add(f"최종값(IPF 뒤) {KOR[t]}", al["final"][i, j], E.loc[(node, h), f"n_{t}_kt"], "버전 kt")
    add("IPF 행 계수", al["RC"][i], KB.loc[(node, h), "row_coef"], "누적 행 맞춤 배수")
    for j, t in enumerate(TT + ["gen"]):
        add(f"IPF 열 계수 {KOR[t]}", al["CC"][j], CCs.loc[h, f"col_coef_{t}"], "누적 열 맞춤 배수")
    srcs.append(dict(cell=cell, node=node, ars=U.ars[i], stop_nm=nm[node], hour=h, d24_month_n=Smon.loc[node, "n"],
                     dong8_202508=U.dong8_202508[i], d25_rows=int(((DAYROWS[BID] == node) & (DAYROWS[HC[h]].fillna(0) > 0)).sum()),
                     ipf_iterations_recomputed=al["it"]))
TR = pd.DataFrame(rows)
TR.to_csv(NEWTAB / "f06_trace.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(srcs).to_csv(NEWTAB / "f06_trace_sources.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 70)
print(TR.to_string(index=False))
print(pd.DataFrame(srcs).to_string(index=False))
mx = TR.absdiff.max()
print("최대 차이:", mx, "빈칸(NaN) 항목 수:", int(TR.absdiff.isna().sum()))
if TR.absdiff.isna().any() or not mx <= 1e-6:
    sys.exit("중단 조건: 계산 추적표 저장값과 재계산값이 1e-6 넘게 다름")
