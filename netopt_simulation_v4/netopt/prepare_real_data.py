"""Build real_traces.npz from the public Irish 5G dataset (Raca et al., ACM MMSys 2020,
github.com/uccmisl/5Gdataset, file 5G-production-dataset.zip).
usage: python prepare_real_data.py path/to/5G-production-dataset.zip

Processing of every measurement file
  1. rows sharing the same timestamp are merged into one row per second (largest DL_bitrate, first other fields)
  2. only rows with NetworkMode == "5G" are kept
  3. the 5G rows are cut into CONTINUOUS segments: a new segment starts whenever a non-5G row or a time gap
     of more than 2 s intervenes, so separated 5G periods are never joined
  4. segments shorter than 30 s are dropped
Streaming traces : segments of the Netflix and Amazon_Prime sessions, DL_bitrate (measured application-layer
                   download rate at the device) in bit/s. It is replayed as a traffic-intensity proxy.
CQI traces       : segments of all sessions with a CQI value (0..15, CQI 0 = out of range is kept as 0).
Output real_traces.npz: stream_rate_bps, stream_len, cqi, cqi_len (padded arrays) and a short summary.
"""
import sys, zipfile, io
import numpy as np, pandas as pd

MIN_LEN = 30
zpath = sys.argv[1]
z = zipfile.ZipFile(zpath)
stream, cqi_seg = [], []
n_rows = n_5g = 0


def segments(d, col):
    """continuous 5G segments of column col (numeric, no NaN) as arrays"""
    t = pd.to_datetime(d["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
    ok = (d["NetworkMode"] == "5G") & d[col].notna() & t.notna()
    brk = (~ok) | (t.diff().dt.total_seconds().fillna(1) > 2)
    seg_id = brk.cumsum()
    out = []
    for _, g in d[ok].groupby(seg_id[ok]):
        if len(g) >= MIN_LEN:
            out.append(g[col].to_numpy(dtype=float))
    return out


for name in z.namelist():
    if not name.endswith(".csv") or "__MACOSX" in name:
        continue
    d = pd.read_csv(io.BytesIO(z.read(name)))
    app = name.split("/")[1]
    d["CQI"] = pd.to_numeric(d["CQI"], errors="coerce")
    d["DL_bitrate"] = pd.to_numeric(d["DL_bitrate"], errors="coerce")
    d = d.groupby("Timestamp", sort=False, as_index=False).agg(
        NetworkMode=("NetworkMode", "first"), CQI=("CQI", "first"), DL_bitrate=("DL_bitrate", "max"))
    n_rows += len(d); n_5g += (d["NetworkMode"] == "5G").sum()
    cqi_seg += [np.clip(s, 0, 15).round() for s in segments(d, "CQI")]
    if app in ("Netflix", "Amazon_Prime"):
        stream += [s * 1000.0 for s in segments(d, "DL_bitrate")]            # kbit/s -> bit/s


def pad(rows):
    m = max(len(r) for r in rows)
    out = np.full((len(rows), m), np.nan)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out, np.array([len(r) for r in rows])


sr, sl = pad(stream); cq, cl = pad(cqi_seg)
np.savez_compressed("real_traces.npz", stream_rate_bps=sr, stream_len=sl, cqi=cq, cqi_len=cl)
print(f"seconds in files: {n_rows}, of which 5G: {n_5g}")
print(f"streaming 5G segments: {len(stream)} ({int(sl.sum())} s)   CQI 5G segments: {len(cqi_seg)} ({int(cl.sum())} s)")
print("share of CQI seconds equal to 0:", float((np.concatenate(cqi_seg) == 0).mean()))
