import csv, io, re, collections

raw = open("/content/ncu3.log", errors="replace").read()
rows, hdr = [], None
for line in raw.splitlines():
    if not line.startswith('"'):
        continue
    try:
        r = next(csv.reader(io.StringIO(line)))
    except Exception:
        continue
    if r and r[0] == "ID":
        hdr = r
    elif hdr and len(r) == len(hdr):
        rows.append(dict(zip(hdr, r)))

kcol = next(h for h in hdr if "Kernel Name" in h)
mcol = next(h for h in hdr if h.strip() == "Metric Name")
vcol = next(h for h in hdr if h.strip() == "Metric Value")
icol = next(h for h in hdr if h.strip() == "ID")
gcol = next((h for h in hdr if h.strip() == "Grid Size"), None)


def num(v):
    v = str(v).strip()
    m = re.match(r"^([\d.]+)\s*(\w*)", v)
    if not m:
        return None
    x = float(m.group(1))
    u = m.group(2).lower()
    if u in ("msecond", "ms"):
        return x * 1000
    if u in ("usecond", "us"):
        return x
    if u in ("nsecond", "ns"):
        return x / 1000
    if u in ("mbyte", "mb"):
        return x
    if u in ("gbyte", "gb"):
        return x * 1024
    if u in ("kbyte", "kb"):
        return x / 1024
    return x


agg = collections.OrderedDict()
for r in rows:
    key = r.get(icol)
    d = agg.setdefault(key, {"k": re.sub(r"<.*", "", r.get(kcol, "")).strip()[:44], "g": r.get(gcol, "")})
    d[r.get(mcol, "")] = r.get(vcol, "")

S = {
    "gpu__time_duration.sum": "dur_us",
    "dram__bytes_read.sum": "dram_MB",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram%",
    "lts__t_sector_hit_rate.pct": "L2hit%",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "L2%",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio": "sec/req",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occ%",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "lgSB",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": "lgThr",
}
rev = {v: k for k, v in S.items()}

print(f"{'#':>2s} {'dur_us':>8s} {'dram_MB':>8s} {'GB/s':>6s} {'dram%':>6s} {'L2hit%':>7s} {'L2%':>5s} {'sec/req':>7s} {'occ%':>5s} {'lgSB':>5s} {'lgThr':>5s}  kernel", flush=True)
for i, d in agg.items():
    def g(n):
        return num(d.get(rev[n], "")) if d.get(rev[n]) is not None else None
    dur, mb = g("dur_us"), g("dram_MB")
    bw = (mb / (dur / 1e6) / 1024) if (dur and mb) else None
    def f(x, fmt="{:.1f}"):
        return fmt.format(x) if x is not None else "-"
    print(f"{i:>2s} {f(dur,'{:.0f}'):>8s} {f(mb):>8s} {f(bw,'{:.0f}'):>6s} {f(g('dram%')):>6s} "
          f"{f(g('L2hit%')):>7s} {f(g('L2%')):>5s} {f(g('sec/req')):>7s} {f(g('occ%')):>5s} "
          f"{f(g('lgSB')):>5s} {f(g('lgThr')):>5s}  {d['k']}", flush=True)
print("PARSE2_DONE")
