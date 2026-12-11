"""验证 notebook：把每个代码单元抽出来依次执行（等价于「全部运行」）。"""
import json, sys, traceback

NB = "/content/clover/Clover-T4-一键启动.ipynb"
nb = json.load(open(NB))
cells = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
print(f"共 {len(cells)} 个代码单元\n", flush=True)

g = {"__name__": "__main__"}
for i, src in enumerate(cells, 1):
    first = src.strip().splitlines()[0][:60]
    print(f"───── 单元 {i}: {first} ─────", flush=True)
    try:
        exec(compile(src, f"<cell{i}>", "exec"), g)
        print(f"✅ 单元 {i} 通过\n", flush=True)
    except Exception:
        print(f"❌ 单元 {i} 失败:\n", flush=True)
        traceback.print_exc()
        sys.exit(1)

print("NOTEBOOK_OK", flush=True)
