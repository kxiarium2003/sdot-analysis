"""s03b - SCRATCH/out/est_YYYYMM.parquet 를 Drive interim/bus65_v7/ 에 올리고 MD5 대조 후 로컬 삭제.

rclone 로그(-v, 1분 통계)는 SCRATCH/out/upload_YYYYMM.log 에 남긴다.
출력: s03b_upload_YM.csv (bytes, md5 local/drive, match)
사용: python3 -I s03b_upload.py <SCRATCH> <YYYYMM>
"""
import sys, subprocess, hashlib
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s00_common import *

SCR, YM = Path(sys.argv[1]), sys.argv[2]
fo = SCR / f"out/est_{YM}.parquet"
lg = SCR / f"out/upload_{YM}.log"
subprocess.run(["rclone", "copy", str(fo), f"{REMOTE}/bus65_v7/", "-v", "--stats", "1m", "--log-file", str(lg)], check=True)
h = hashlib.md5()
with open(fo, "rb") as f:
    for blk in iter(lambda: f.read(1 << 20), b""):
        h.update(blk)
rm = subprocess.run(["rclone", "md5sum", f"{REMOTE}/bus65_v7/est_{YM}.parquet"], capture_output=True, text=True, check=True).stdout.split()
r = dict(ym=YM, bytes=fo.stat().st_size, md5_local=h.hexdigest(), md5_drive=(rm[0] if rm else ""))
r["md5_match"] = r["md5_local"] == r["md5_drive"]
pd.Series(r).to_csv(OUT / f"s03b_upload_{YM}.csv", header=["value"], encoding="utf-8-sig")
assert r["md5_match"], "MD5 불일치 - 로컬 파일 유지"
fo.unlink()
print(r)
