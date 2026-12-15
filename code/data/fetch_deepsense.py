"""List and partially extract DeepSense 6G scenario zips from Dropbox via HTTP range requests.
Only the scenario CSV, mmWave power vectors, GPS files and small resource files are extracted
(camera, LiDAR and radar data are skipped). Licence: CC BY-NC-ND 4.0 (do not redistribute data).

usage: python fetch_deepsense.py list            -> raw/<sc>_members.json (names, sizes)
       python fetch_deepsense.py extract [sc..]  -> raw/scenarioN/...
"""
import json, os, re, sys, hashlib, time
import remotezip
import os
DCN_ROOT = os.environ.get("DCN_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

LINKS = {
    31: os.environ.get("DS_LINK_31", "<download link for scenario 31 from deepsense6g.net, after registration>"),
    32: os.environ.get("DS_LINK_32", "<download link for scenario 32 from deepsense6g.net, after registration>"),
    33: os.environ.get("DS_LINK_33", "<download link for scenario 33 from deepsense6g.net, after registration>"),
    34: os.environ.get("DS_LINK_34", "<download link for scenario 34 from deepsense6g.net, after registration>"),
    23: os.environ.get("DS_LINK_23", "<download link for scenario 23 from deepsense6g.net, after registration>"),
    9: os.environ.get("DS_LINK_9", "<download link for scenario 9 from deepsense6g.net, after registration>"),
    8: os.environ.get("DS_LINK_8", "<download link for scenario 8 from deepsense6g.net, after registration>"),
}
ROOT = DCN_ROOT + r"\data\raw"
SKIP = re.compile(r"(camera|lidar|radar|image|\.jpe?g$|\.png$|\.mp4$|\.avi$|\.pcd$|\.ply$|\.bag$)", re.I)


def keep(name):
    if name.endswith("/"):
        return False
    return not SKIP.search(name)


def open_zip(sc):
    for attempt in range(5):
        try:
            return remotezip.RemoteZip(LINKS[sc], timeout=120)
        except Exception as e:
            print(sc, "retry", attempt, e, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"cannot open {sc}")


def do_list(scs):
    os.makedirs(ROOT, exist_ok=True)
    for sc in scs:
        with open_zip(sc) as z:
            info = [(i.filename, i.file_size, i.compress_size) for i in z.infolist()]
        tot = sum(s for _, s, _ in info)
        kept = [(n, s) for n, s, _ in info if keep(n)]
        json.dump({"scenario": sc, "n_files": len(info), "total_bytes": tot,
                   "kept_files": len(kept), "kept_bytes": sum(s for _, s in kept),
                   "members_kept": kept[:5000]},
                  open(os.path.join(ROOT, f"sc{sc}_members.json"), "w"), indent=1)
        print(f"sc{sc}: {len(info)} files, {tot/1e9:.2f} GB; keep {len(kept)} files, {sum(s for _, s in kept)/1e6:.1f} MB", flush=True)


def _worker(sc, out, chunk, tag):
    z = open_zip(sc)
    n_ok = 0
    for k, n in enumerate(chunk):
        dest = os.path.join(out, n.replace("/", os.sep))
        if os.path.exists(dest) and os.path.getsize(dest) == z.getinfo(n).file_size:
            continue
        for attempt in range(6):
            try:
                z.extract(n, out)
                n_ok += 1
                break
            except Exception as e:
                print(sc, tag, n, "retry", attempt, repr(e)[:120], flush=True)
                time.sleep(3 * (attempt + 1))
                try:
                    z.close()
                except Exception:
                    pass
                z = open_zip(sc)
        if (k + 1) % 1000 == 0:
            print(f"sc{sc} worker{tag}: {k+1}/{len(chunk)}", flush=True)
    z.close()
    return n_ok


def do_extract(scs, nthreads=12):
    from concurrent.futures import ThreadPoolExecutor
    for sc in scs:
        out = os.path.join(ROOT, f"scenario{sc}")
        os.makedirs(out, exist_ok=True)
        with open_zip(sc) as z:
            names = [i.filename for i in z.infolist() if keep(i.filename)]
        chunks = [names[i::nthreads] for i in range(nthreads)]
        with ThreadPoolExecutor(nthreads) as ex:
            res = list(ex.map(lambda a: _worker(sc, out, a[1], a[0]), enumerate(chunks)))
        print(f"sc{sc}: {len(names)} files wanted, {sum(res)} newly extracted", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    scs = [int(x) for x in sys.argv[2:]] or list(LINKS)
    {"list": do_list, "extract": do_extract}[cmd](scs)
