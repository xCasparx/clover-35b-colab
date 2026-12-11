import subprocess
print(subprocess.run("curl -s -o /dev/null -w %{http_code} http://127.0.0.1:8888/health", shell=True, capture_output=True, text=True).stdout)
