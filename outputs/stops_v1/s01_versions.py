"""s01 - D21 서울시 버스정류소 위치정보 판본 목록.

입력: data/raw/D21_bus_stop_location/ 의 xlsx 15개 + 2024년 CSV 1개(기준일 4개), Drive 같은 폴더 목록(rclone md5sum)
출력: s01_d21_versions.csv (판본별 요약), s01_d21_long.parquet (전 판본 긴 표, s02~s05 입력), s01_log.txt
사용: python3 -I s01_versions.py
"""
import sys, subprocess, hashlib, unicodedata
sys.path.insert(0, __import__("os").path.dirname(__file__))
from s00_common import *

log = []
# ---- Drive 목록·해시
r = subprocess.run(["rclone", "md5sum", REMOTE_D21], capture_output=True, text=True)
drive = {}
for line in r.stdout.splitlines():
    h, name = line.split("  ", 1)
    drive[unicodedata.normalize("NFC", name)] = h
log.append(f"Drive {REMOTE_D21}: 파일 {len(drive)}개 (rclone rc={r.returncode})")

files = sorted(D21.glob("서울시버스정류소위치정보(*).xlsx")) + sorted(D21.glob("2024년*.csv"))
parts = []
for f in files:
    parts.append(read_xlsx(f) if f.suffix == ".xlsx" else read_csv2024(f))
raw = pd.concat(parts, ignore_index=True)
raw["file"] = raw.file.map(lambda n: unicodedata.normalize("NFC", n))
raw["ars"] = norm_ars(raw.ars_raw)
raw["ars_zfilled"] = raw.ars.ne(raw.ars_raw.astype("string").str.strip()).fillna(False)
raw["ars_ok"] = ars_valid(raw.ars)
raw["complete"] = ~raw.ver.isin(INCOMPLETE)

rows = []
for (ver, fname), g in raw.groupby(["ver", "file"], sort=False):
    f = D21 / fname
    md5 = hashlib.md5(f.read_bytes()).hexdigest()
    ok = g[g.ars_ok]
    an = ok.groupby("ars").node.nunique()
    na = g.groupby("node").ars.nunique()
    dec = g.x.astype(str).str.split(".").str[1].str.len()
    if f.suffix == ".xlsx":
        cols = ",".join(pd.read_excel(f, nrows=0).columns)
    else:
        cols = ",".join(pd.read_csv(f, nrows=0, encoding="cp949").columns)
    rows.append(dict(
        ver=ver, kind=f.suffix[1:], complete=bool(g.complete.iloc[0]),
        local_path=str(f.relative_to(ROOT)), drive_path=f"{REMOTE_D21}/{fname}" if fname in drive else "",
        same_md5_as_drive=(drive.get(fname) == md5) if fname in drive else None,
        rows=len(g), uniq_ars=ok.ars.nunique(), uniq_node=g.node.nunique(),
        ars_invalid_rows=int((~g.ars_ok).sum()), ars_invalid_values=";".join(sorted(g.loc[~g.ars_ok, "ars"].fillna("<NA>").unique())),
        ars_zfilled_rows=int(g.ars_zfilled.sum()), virtual_type_rows=int((g.stype == "가상정류장").sum()), stype_na_rows=int(g.stype.isna().sum()),
        ars_multi_node=int((an > 1).sum()), ars_multi_node_rows=int(ok.ars.isin(an[an > 1].index).sum()), node_multi_ars=int((na > 1).sum()),
        node_na=int(g.node.isna().sum()), xy_na=int((g.x.isna() | g.y.isna()).sum()),
        x_min=g.x.min(), x_max=g.x.max(), y_min=g.y.min(), y_max=g.y.max(), x_decimals_max=int(dec.max()),
        crs="WGS84 경위도(EPSG:4326)로 판단" if (g.x.between(124, 132).all() and g.y.between(33, 39).all()) else "확인 필요",
        columns=cols))
v = pd.DataFrame(rows).sort_values("ver")
v.to_csv(OUT / "s01_d21_versions.csv", index=False, encoding="utf-8-sig")

keep = ["ver", "file", "complete", "ars", "ars_raw", "ars_ok", "ars_zfilled", "node", "stop_nm", "x", "y", "stype"]
raw[keep].astype({"ars": "string", "ars_raw": "string", "node": "string", "stop_nm": "string", "stype": "string"}).to_parquet(LONG, index=False)

log.append(f"판본 {len(v)}개 (완전판 {int(v.complete.sum())}개), 행 합계 {len(raw):,}")
log.append(f"Drive에 없는 로컬 파일: {sorted(set(raw.file) - set(drive))}")
log.append(f"Drive에만 있는 파일: {sorted(set(drive) - set(raw.file) - {'컬럼정의_서울시 버스정류소 위치정보.xlsx'})}")
log.append(f"md5 다름: {v.loc[v.same_md5_as_drive == False, 'ver'].tolist()}")
# 2024 CSV ARS 0 채움 검증: 같은 NODE 가 20240903판에 있을 때 ARS 가 같은지
ref = raw[raw.ver == "20240903"].set_index("node").ars
c = raw[raw.ars_zfilled & raw.node.isin(ref.index)]
log.append(f"CSV 0 채움 행 {int(raw.ars_zfilled.sum()):,} 중 20240903판에 같은 NODE 있는 {len(c):,}행: ARS 같음 {int((c.ars == c.node.map(ref)).sum()):,}")
(OUT / "s01_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
print("\n".join(log))
print(v[["ver", "kind", "complete", "rows", "uniq_ars", "uniq_node", "ars_invalid_rows", "ars_zfilled_rows", "virtual_type_rows", "ars_multi_node", "node_multi_ars", "x_decimals_max"]].to_string(index=False))
