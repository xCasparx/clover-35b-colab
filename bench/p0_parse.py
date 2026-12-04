import csv, io, re, collections

raw = open("/content/ncu2.log", errors="replace").read()
rows = []
hdr = None
for line in raw.splitlines():
    if not line.startswith('"'):
        continue
    try:
        r = next(csv.reader(io.StringIO(line)))
    except Exception:
        continue
    if r and r[0] == "ID":
        hdr = r
        continue
    if hdr and len(r) == len(hdr):
        rows.append(dict(zip(hdr, r)))

print("header:", hdr, flush=True)
print("rows:", len(rows), flush=True)

# 找出列名
kcol = next((h for h in hdr if "Kernel Name" in h), None)
mcol = next((h for h in hdr if h.strip() == "Metric Name"), None)
vcol = next((h for h in hdr if h.strip() == "Metric Value"), None)
icol = next((h for h in hdr if h.strip() == "ID"), None)
print("kcol=", kcol, "mcol=", mcol, "vcol=", vcol, flush=True)

SHORT = {
    "gpu__time_duration.sum": "dur_us",
    "dram__bytes_read.sum": "dram_MB",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "lts__t_sector_hit_rate.pct": "L2hit_pct",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed": "L2_pct",
    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio": "sec/req",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occup_pct",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "stall_lg_sb",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio": "stall_sh_sb",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": "stall_lg_thr",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "ld_sectors",
}

data = collections.OrderedDict()
for r in rows:
    k = r.get(kcol, "?")
    key = (r.get(icol), re.sub(r"<.*", "", k)[:52])
    data.setdefault(key, {})[SHORT.get(r.get(mcol, ""), r.get(mcol, ""))] = r.get(vcol, "")

print(f"\n{'kernel':54s} {'dur_us':>9s} {'dram_MB':>8s} {'dram%':>6s} {'L2hit%':>7s} {'L2%':>6s} {'sec/req':>7s} {'occ%':>6s} {'lgSB':>6s}", flush=True)
for (i, k), m in data.items():
    def g(name, div=1.0):
        v = m.get(name, "")
        try:
            return f"{float(v)/div:.1f}"
        except Exception:
            return "-"
    print(f"{k:54s} {g('dur_us',1000):>9s} {g('dram_MB',1e6):>8s} {g('dram_pct'):>6s} "
          f"{g('L2hit_pct'):>7s} {g('L2_pct'):>6s} {g('sec/req'):>7s} {g('occup_pct'):>6s} {g('stall_lg_sb'):>6s}", flush=True)
print("P0_PARSE_DONE")
