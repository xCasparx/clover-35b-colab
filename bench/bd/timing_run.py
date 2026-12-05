import subprocess, re

P = "/content/repo/app/bd.cpp"
s = open(P).read()

if "TIMING" not in s:
    s = s.replace("""    bool use_snap = !E.replay && snapshot(E);""",
                  """    bool use_snap = !E.replay && snapshot(E);
    double t_rest = 0, t_fwd = 0;   // TIMING""", 1)
    old = """            if (use_snap) {
                with_prefix = false;
                ok = restore(E) && decode_block(E, seq, blk, pending, false);
                if (!ok) { use_snap = false; with_prefix = true; }
            }
            if (with_prefix) {
                llama_memory_clear(E.mem, true);
                ok = decode_block(E, seq, blk, pending, true);
                if (!ok) { fprintf(stderr, "[bd] decode failed\\n"); return false; }
            }"""
    new = """            if (use_snap) {
                with_prefix = false;
                double _t = now_ms();
                ok = restore(E);
                t_rest += now_ms() - _t;   // TIMING
                if (ok) {
                    _t = now_ms();
                    ok = decode_block(E, seq, blk, pending, false);
                    t_fwd += now_ms() - _t;   // TIMING
                }
                if (!ok) { use_snap = false; with_prefix = true; }
            }
            if (with_prefix) {
                llama_memory_clear(E.mem, true);
                double _t = now_ms();
                ok = decode_block(E, seq, blk, pending, true);
                t_fwd += now_ms() - _t;   // TIMING
                if (!ok) { fprintf(stderr, "[bd] decode failed\\n"); return false; }
            }"""
    if old in s:
        s = s.replace(old, new, 1)
    old2 = '''    fprintf(stderr, "[bd] %d tokens, %d blocks, %d steps, %.1fs, %.2f tok/s\\n",'''
    new2 = '''    fprintf(stderr, "[bd] timing: restore=%.2fs fwd=%.2fs (fwd %.0f%%) gen=%.2fs\\n",
            t_rest / 1000.0, t_fwd / 1000.0,
            100.0 * t_fwd / (t_rest + t_fwd + 1e-9), (now_ms() - t0) / 1000.0);
    fprintf(stderr, "[bd] %d tokens, %d blocks, %d steps, %.1fs, %.2f tok/s\\n",'''
    if old2 in s:
        s = s.replace(old2, new2, 1)
    open(P, "w").write(s)
    print("patched", flush=True)
else:
    print("already patched", flush=True)

B = "/content/cs2/build/bin"
rc, out = subprocess.run(
    f"g++ -O2 -std=c++17 {P} -I/tmp/src/ggml/include -I/tmp/src/include -L{B} "
    f"-lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,{B} -o /content/bd",
    shell=True, capture_output=True, text=True).returncode, ""
print("build rc=", rc, flush=True)

r = subprocess.run(
    f"LD_LIBRARY_PATH={B}:/usr/local/cuda-13.0/compat /content/bd -m /content/models/clover.gguf "
    f"-ngl 99 -c 4096 -p 'Write a short story about a lighthouse keeper.' -n 96 --snapshot",
    shell=True, capture_output=True, text=True, timeout=1500)
for line in r.stderr.splitlines():
    if "[bd]" in line:
        print("  ", line, flush=True)
print("TIMING_DONE")
