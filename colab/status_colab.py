import subprocess

for f in ("/content/setup.log", "/content/server.log"):
    print(f"\n───── {f} ─────")
    try:
        with open(f, "r", errors="replace") as fh:
            lines = fh.readlines()
        print("".join(lines[-40:]))
    except FileNotFoundError:
        print("(missing)")

out = subprocess.run(["curl", "-s", "--max-time", "4", "http://127.0.0.1:8080/health"],
                     capture_output=True, text=True).stdout
print("\nhealth:", out[:200] or "(no response)")
