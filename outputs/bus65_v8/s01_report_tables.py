"""s01 - 서울 교통이용 통계보고서 월간 PDF(data/reports/monthly_report_YYYYMM.pdf) 표 추출과 대조, 4개월.

추출 코드는 outputs/bus65_v6/s01_report_tables.py 와 같다(macOS PDFKit 단어 좌표, 표 제목으로 표 찾기).
  (a) 10쪽 "①이용자유형별상세현황"   -> types.csv  (ym, period[월평균/주중평균/주말평균], row[전체/버스/지하철/버스+지하철], type, trips)
  (b) 11쪽 "○통행행태"               -> pattern.csv (ym, pattern, type, pct, bus_boards)
  (c) 12쪽 유형 x 시간대(전체)        -> type_hour.csv (ym, hour, type, count), hour=-1 은 전체 행
  (d) 7·8·9쪽 시간대별 이용건수 버스 열 -> bus_hour.csv (ym, daytype[전체/주중/주말], hour, bus), bus_total.csv
  (d') 15쪽 버스 유형별 일평균(승차기준) 전체 열 -> bus_total.csv bus_total_bytype
대조
  1. v6 가 같은 PDF 에서 뽑은 표(outputs/bus65_v6/s01_report_*.csv)와 값이 모두 같은지
  2. 뽑은 숫자 하나하나가 그 쪽 PDF 단어 목록에 그대로 있는지(쪽별 문자열 대조)
  3. 월평균 = (주중 일수 x 주중 + 주말 일수 x 주말) / 일수 (8/15 주중) 가 맞는지: (a) 모든 칸, (d) 버스 전체, (d') 전체
출력: Drive interim/bus65_v8/tables/s01_*.csv, s01_log.txt
사용: python3 -I -B s01_report_tables.py
"""
import re, sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

YMS = MS
TYPES = ["전체", "일반", "어린이", "청소년", "경로", "장애인", "기타"]
NUM = re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?")
tool = SCR / "tools" / "pdfwords"
if not tool.exists():
    tool.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["swiftc", "-O", str(ROOT / "outputs/bus65_v6/s01_pdfwords.swift"), "-o", str(tool)], check=True)

WORDS = {}


def lines_of(ym):
    f = SCR / "txt" / f"w_{ym}.tsv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(tool), str(REPORTS / f"monthly_report_{ym}.pdf"), str(f)], check=True)
    w = pd.read_csv(f, sep="\t", dtype={"word": str}).dropna(subset=["word"])
    WORDS[ym] = w
    out = []
    for (p, y), g in w.groupby(["page", "y"], sort=True):
        g = g.sort_values("x0")
        out.append({"page": p, "y": y, "words": list(zip(g.x0, g.x1, g.word)), "text": " ".join(g.word), "ns": "".join(g.word)})
    return out


def find_title(L, title):
    return [i for i, l in enumerate(L) if title in l["ns"]]


def header_cols(l, names):
    xs, j = [], 0
    for x0, x1, wd in l["words"]:
        if j < len(names) and wd == names[j]:
            xs.append((x0 + x1) / 2)
            j += 1
    assert j == len(names), (l["text"], names)
    return xs


def assign(l, xs, pat):
    vals = [None] * len(xs)
    toks = []
    for x0, x1, wd in l["words"]:
        parts = pat.findall(wd)
        if not parts or "▲" in wd or "▼" in wd:
            continue
        if len(parts) == 1:
            toks.append(((x0 + x1) / 2, parts[0]))
        else:
            n = sum(len(p) for p in parts)
            c = x0
            for p in parts:
                wdt = (x1 - x0) * len(p) / n
                toks.append((c + wdt / 2, p))
                c += wdt
    for cx, v in toks:
        k = min(range(len(xs)), key=lambda i: abs(xs[i] - cx))
        assert vals[k] is None, ("열 충돌", l["text"])
        vals[k] = v
    return vals


PAT_LAB = ["단독_소계", "단독_버스", "단독_지하철", "환승_소계",
           "2회_소계", "2회_버스2회", "2회_지하철2회", "2회_버스1회지하철1회",
           "3회_소계", "3회_버스3회", "3회_지하철3회", "3회_버스+지하철",
           "4회_소계", "4회_버스4회", "4회_지하철4회", "4회_버스+지하철",
           "5회_소계", "5회_버스5회", "5회_지하철5회", "5회_버스+지하철"]
PAT_KEY = ["소계", "버스", "지하철", "소계", "소계", "버스2회", "지하철2회", "버스1회,지하철1회",
           "소계", "버스3회", "지하철3회", "버스+지하철", "소계", "버스4회", "지하철4회", "버스+지하철",
           "소계", "버스5회", "지하철5회", "버스+지하철"]
# 버스 승차 횟수 b_j. "버스+지하철"(3회 이상)은 v6·v7 과 같이 n회의 절반 [가정: 구성 미상]
BUS_N = {"단독_버스": 1, "2회_버스2회": 2, "2회_버스1회지하철1회": 1, "3회_버스3회": 3, "3회_버스+지하철": 1.5,
         "4회_버스4회": 4, "4회_버스+지하철": 2, "5회_버스5회": 5, "5회_버스+지하철": 2.5}

rows_a, rows_b, rows_c, rows_d, rows_dh, rows_d2, log, tokchk = [], [], [], [], [], [], [], []


def tok(ym, page, s, what):
    """추출한 숫자 문자열 s 가 그 쪽 단어 안에 있는지."""
    w = WORDS[ym]
    ok = w[w.page == page].word.str.contains(re.escape(s), regex=True).any()
    tokchk.append((ym, page, what, s, bool(ok)))


for ym in YMS:
    L = lines_of(ym)
    # (a)
    ti = find_title(L, "이용자유형별상세현황"); assert len(ti) == 1
    page = L[ti[0]]["page"]
    hi = next(i for i in range(ti[0], len(L)) if L[i]["page"] == page and L[i]["ns"].startswith("구분전체일반어린이"))
    xs = header_cols(L[hi], ["구분"] + TYPES)[1:]
    vals = []
    for l in L[hi + 1:]:
        if l["page"] != page:
            break
        if "%" in l["text"] or "▲" in l["text"] or "▼" in l["text"]:
            continue
        v = assign(l, xs, NUM)
        if sum(x is not None for x in v) == 7:
            for x in v:
                tok(ym, page, x, "a")
            vals.append([int(x.replace(",", "")) for x in v])
    assert len(vals) == 12
    for bi, period in enumerate(["월평균", "주중평균", "주말평균"]):
        for rn, r in zip(["전체", "버스", "지하철", "버스+지하철"], vals[bi * 4:(bi + 1) * 4]):
            for t, v in zip(TYPES, r):
                rows_a.append((ym, page, period, rn, t, v))
    log.append(f"{ym} (a) PDF {page}쪽 12행 x 7열")
    # (b)
    ti = find_title(L, "○통행행태"); assert len(ti) == 1
    page = L[ti[0]]["page"]
    hi = next(i for i in range(ti[0], len(L)) if L[i]["ns"].startswith("구분전체일반어린이"))
    xs = header_cols(L[hi], ["구분"] + TYPES)[1:]
    xcut = xs[0] - 25
    rows = []
    for l in L[hi + 1:]:
        if l["page"] != page or "이용요금" in l["ns"]:
            break
        v = [None] * 7
        lab = "".join(wd for x0, x1, wd in l["words"] if x1 < xcut)
        for x0, x1, wd in l["words"]:
            if x0 < xcut:
                continue
            m = re.fullmatch(r"(\d+\.\d)%|-", wd)
            assert m, (ym, "b 값", wd)
            k = min(range(7), key=lambda i: abs(xs[i] - (x0 + x1) / 2))
            v[k] = float(m.group(1)) if m.group(1) else 0.0
            if m.group(1):
                tok(ym, page, m.group(1) + "%", "b")
        if any(x is not None for x in v):
            assert all(x is not None for x in v)
            rows.append((lab, v))
    assert len(rows) == 20
    for (lab, v), key, name in zip(rows, PAT_KEY, PAT_LAB):
        assert lab.endswith(key), (ym, lab, key)
        for t, x in zip(TYPES, v):
            rows_b.append((ym, page, name, t, x, BUS_N.get(name, 0)))
    log.append(f"{ym} (b) PDF {page}쪽 20행 x 7열")
    # (c), (d)
    for dt in ["전체", "주중", "주말"]:
        for t0 in find_title(L, f"○시간대별이용건수({dt})"):
            page = L[t0]["page"]
            hi = next(i for i in range(t0, len(L)) if L[i]["page"] == page and L[i]["ns"].startswith(("합계일반", "버스지하철")))
            is_type = L[hi]["ns"].startswith("합계일반")
            names = ["합계", "일반", "어린이", "청소년", "경로", "장애인", "기타"] if is_type else ["버스", "지하철", "따릉이", "택시"] * 2
            xs = header_cols(L[hi], names)
            tab = {}
            for l in L[hi + 1:]:
                if l["page"] != page:
                    break
                m = re.match(r"(전체|(\d\d)[∼~](\d\d)시)", l["ns"])
                if not m:
                    continue
                h = -1 if m.group(1) == "전체" else int(m.group(2))
                ws = [w for w in l["words"] if not re.match(r"(전체|\d\d[∼~]\d\d시)", w[2])]
                v = assign({"words": ws, "text": l["text"]}, xs, NUM)
                k = 7 if is_type else 4
                for x in v[:k]:
                    if x is not None:
                        tok(ym, page, x, "c" if is_type else "d")
                tab[h] = [int(x.replace(",", "")) if x is not None else None for x in v[:k]]
            assert sorted(tab) == list(range(-1, 24))
            if is_type:
                for h, v in tab.items():
                    for t, x in zip(["전체"] + TYPES[1:], v):
                        rows_c.append((ym, page, h, t, x))
                log.append(f"{ym} (c) PDF {page}쪽 유형 x 시간대(전체) 25행 x 7열")
            else:
                bus = {h: v[0] for h, v in tab.items()}
                rows_d.append((ym, page, dt, bus[-1], sum(bus[h] for h in range(24))))
                for h in range(24):
                    rows_dh.append((ym, page, dt, h, bus[h]))
                log.append(f"{ym} (d) PDF {page}쪽 버스 {dt} 전체 {bus[-1]:,} 시간합 {sum(bus[h] for h in range(24)):,}")
    # (d')
    ti = find_title(L, "버스유형별일평균이용건수"); assert len(ti) == 1
    page = L[ti[0]]["page"]
    hi = next(i for i in range(ti[0], len(L)) if L[i]["page"] == page and L[i]["ns"].startswith("구분(일평균)전체간선"))
    xs = header_cols(L[hi], ["전체", "간선", "지선", "광역", "순환", "마을"])
    got = {}
    for l in L[hi + 1:]:
        m = re.match(r"(전체|주중|주말)", l["ns"])
        if l["page"] != page or len(got) == 3:
            break
        if m and m.group(1) not in got:
            ws = [w for w in l["words"] if not re.match(r"(전체|주중|주말)$", w[2])]
            if ws and ws[0][2].startswith(("전체", "주중", "주말")):
                ws[0] = (ws[0][0], ws[0][1], ws[0][2][2:])
            v = assign({"words": ws, "text": l["text"]}, xs, NUM)
            tok(ym, page, v[0], "d'")
            got[m.group(1)] = int(v[0].replace(",", ""))
    for dt, v in got.items():
        rows_d2.append((ym, page, dt, v))
    log.append(f"{ym} (d') PDF {page}쪽 버스 유형별(승차기준) 전체 {got['전체']:,} 주중 {got['주중']:,} 주말 {got['주말']:,}")

A = pd.DataFrame(rows_a, columns=["ym", "page", "period", "row", "type", "trips"])
B = pd.DataFrame(rows_b, columns=["ym", "page", "pattern", "type", "pct", "bus_boards"])
C = pd.DataFrame(rows_c, columns=["ym", "page", "hour", "type", "count"])
D = pd.DataFrame(rows_d, columns=["ym", "page", "daytype", "bus_total", "bus_hour_sum"])
DH = pd.DataFrame(rows_dh, columns=["ym", "page", "daytype", "hour", "bus"])
D2 = pd.DataFrame(rows_d2, columns=["ym", "page_bytype", "daytype", "bus_total_bytype"])
D = D.merge(D2, on=["ym", "daytype"])
TK = pd.DataFrame(tokchk, columns=["ym", "page", "table", "value", "found_in_page_words"])
for df, n in [(A, "s01_types.csv"), (B, "s01_pattern.csv"), (C, "s01_type_hour.csv"), (D, "s01_bus_total.csv"), (DH, "s01_bus_hour.csv"), (TK, "s01_token_check.csv")]:
    save_tab(df, n)

# ---- 대조 1: v6 추출본
V6 = ROOT / "outputs/bus65_v6"
cmp = []
a6 = pd.read_csv(V6 / "s01_report_types.csv", dtype={"ym": str}).merge(A, on=["ym", "period", "row", "type"], suffixes=("_v6", ""))
cmp.append(("(a) 10쪽", len(a6), int((a6.trips_v6 != a6.trips).sum())))
b6 = pd.read_csv(V6 / "s01_report_pattern.csv", dtype={"ym": str}).merge(B, on=["ym", "pattern", "type"], suffixes=("_v6", ""))
cmp.append(("(b) 11쪽", len(b6), int((b6.pct_v6 != b6.pct).sum())))
c6 = pd.read_csv(V6 / "s01_report_type_hour.csv", dtype={"ym": str}).merge(C, on=["ym", "hour", "type"], suffixes=("_v6", ""))
cmp.append(("(c) 12쪽", len(c6), int((c6.count_v6 != c6["count"]).sum())))
d6 = pd.read_csv(V6 / "s01_report_bus_hour.csv", dtype={"ym": str}).merge(DH, on=["ym", "daytype", "hour"], suffixes=("_v6", ""))
cmp.append(("(d) 7·8·9쪽", len(d6), int((d6.bus_v6 != d6.bus).sum())))
CMP = pd.DataFrame(cmp, columns=["table", "cells", "diff_cells"])
save_tab(CMP, "s01_cmp_v6.csv")

# ---- 대조 3: 월평균 검산 (8/15 주중)
mv = []
for ym in YMS:
    n = ndays(ym); N = n["weekday"] + n["weekend"]
    n_alt = dict(n)
    if ym[4:] == "08":
        n_alt = {"weekday": n["weekday"] - 1, "weekend": n["weekend"] + 1}  # 8/15 를 주말로 둘 때
    x = A[A.ym == ym].pivot_table(index=["row", "type"], columns="period", values="trips")
    for (rw, t), r in x.iterrows():
        f = (n["weekday"] * r["주중평균"] + n["weekend"] * r["주말평균"]) / N
        g = (n_alt["weekday"] * r["주중평균"] + n_alt["weekend"] * r["주말평균"]) / N
        mv.append(dict(ym=ym, table="(a) 10쪽", row=rw, type=t, reported=r["월평균"], calc_0815_weekday=f, diff=r["월평균"] - f,
                       calc_0815_weekend=g, diff_alt=r["월평균"] - g))
    for col, tb in [("bus_total", "(d) 7·8·9쪽 버스"), ("bus_total_bytype", "(d') 15쪽 버스")]:
        y = D[D.ym == ym].set_index("daytype")[col]
        f = (n["weekday"] * y["주중"] + n["weekend"] * y["주말"]) / N
        g = (n_alt["weekday"] * y["주중"] + n_alt["weekend"] * y["주말"]) / N
        mv.append(dict(ym=ym, table=tb, row="버스", type="전체", reported=y["전체"], calc_0815_weekday=f, diff=y["전체"] - f,
                       calc_0815_weekend=g, diff_alt=y["전체"] - g))
MV = pd.DataFrame(mv)
MV["ok"] = MV["diff"].abs() <= 1.0  # 반올림 허용 1건
save_tab(MV, "s01_month_avg_check.csv")

sm = MV.groupby(["ym", "table"]).agg(cells=("ok", "size"), ok=("ok", "sum"), max_absdiff=("diff", lambda s: s.abs().max()),
                                     max_absdiff_if_0815_weekend=("diff_alt", lambda s: s.abs().max())).reset_index()
P = DH.pivot_table(index="hour", columns=["ym", "daytype"], values="bus")
same = bool((P[("202508", "주말")] == P[("202507", "주말")]).all())
log += ["", "대조1 v6 추출본과 차이 칸:", CMP.to_string(index=False),
        "", f"대조2 PDF 단어 대조: {len(TK)}개 중 찾지 못함 {int((~TK.found_in_page_words).sum())}개",
        "", "대조3 월평균 검산(8/15 주중, 허용 1):", sm.to_string(index=False),
        "", f"2025-08 주말(9쪽) 24칸 == 2025-07 주말 24칸: {same}"]
(TAB / "s01_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
print("\n".join(log))
