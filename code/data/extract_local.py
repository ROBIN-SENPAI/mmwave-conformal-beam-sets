"""Extract only CSV, mmWave power and GPS (+small text resources) from a local DeepSense zip.
usage: python extract_local.py <zip> <scenario_number>"""
import os, re, sys, zipfile
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

SKIP = re.compile(r"(camera|lidar|radar|image|\.jpe?g$|\.png$|\.mp4$|\.avi$|\.pcd$|\.ply$|\.bag$|\.npy$|\.bin$)", re.I)
zp, sc = sys.argv[1], sys.argv[2]
out = os.path.join(DCN_ROOT + r"\data\raw", f"scenario{sc}")
os.makedirs(out, exist_ok=True)
z = zipfile.ZipFile(zp)
bad = z.testzip()
if bad:
    sys.exit(f"CORRUPT member {bad} in {zp}")
names = [n for n in z.namelist() if not n.endswith("/") and not SKIP.search(n)]
for n in names:
    z.extract(n, out)
print(f"sc{sc}: extracted {len(names)} of {len(z.namelist())} members to {out}", flush=True)
