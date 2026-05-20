"""check_download.py — 一键查 31B 下载进度。

用法:
    python J:\\amr\\neuron_transplant\\scripts\\check_download.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paramiko

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"

CMD = r"""
set +e
echo '=== main dir files ==='
ls -lh /root/autodl-tmp/gemma-4-31B-it/ | grep -E 'safetensors|tokenizer|config'
echo '=== temp partial size ==='
du -sh /root/autodl-tmp/gemma-4-31B-it/._____temp/ 2>/dev/null || echo 'no temp dir'
echo '=== total dir size ==='
du -sh /root/autodl-tmp/gemma-4-31B-it/
echo '=== process status ==='
PID=$(pgrep -af 'modelscope download' | grep -v bash | awk '{print $1}' | head -1)
if [ -n "$PID" ]; then
  echo "RUNNING  PID=$PID"
  LATEST_LOG=$(ls -t /root/autodl-tmp/download*.log 2>/dev/null | head -1)
  echo "log: $LATEST_LOG"
  tail -2 "$LATEST_LOG" 2>/dev/null
else
  if [ -f /root/autodl-tmp/gemma-4-31B-it/model-00001-of-00002.safetensors ] && [ -f /root/autodl-tmp/gemma-4-31B-it/model-00002-of-00002.safetensors ]; then
    echo 'COMPLETED - both shards present'
  else
    echo 'STOPPED - process not running, shard 1 still in temp or missing'
  fi
fi
echo '=== GPU ==='
nvidia-smi -L 2>/dev/null | head -2 || echo 'no GPU'
"""

sys.stdout.reconfigure(encoding="utf-8")
cli = paramiko.SSHClient()
cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
stdin, stdout, stderr = cli.exec_command(CMD, timeout=30)
print(stdout.read().decode("utf-8", errors="replace"))
err = stderr.read().decode("utf-8", errors="replace")
if err.strip():
    print(f"--- stderr ---\n{err}")
cli.close()
