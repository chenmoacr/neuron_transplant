"""fast_download.py — tuned paramiko + parallel for max throughput

优化:
  - window_size = 64 MB (默认 ~2 MB)
  - 取消 rekey 限制 (REKEY_BYTES/PACKETS 极大值)
  - MAX_REQUEST_SIZE = 1 MB (默认 32KB)
  - 显式 prefetch() 全文件
  - 3 个文件并行下载 (各自独立 SSH 连接)
"""
import os, sys, time, threading
import paramiko

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"

OUT_DIR = r"J:\amr\neuron_transplant\outputs"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    ("/root/autodl-tmp/chain_manifest.json",         os.path.join(OUT_DIR, "chain_manifest.json")),
    ("/root/autodl-tmp/chain_code_lc_gemini.pt",     os.path.join(OUT_DIR, "chain_code_lc_gemini.pt")),
    ("/root/autodl-tmp/chain_thought_synth_html.pt", os.path.join(OUT_DIR, "chain_thought_synth_html.pt")),
    ("/root/autodl-tmp/chain_code_html_gemini.pt",   os.path.join(OUT_DIR, "chain_code_html_gemini.pt")),
]


def tuned_connect():
    t = paramiko.Transport((HOST, PORT))
    t.default_window_size = 64 * 1024 * 1024   # 64 MB SSH window
    t.packetizer.REKEY_BYTES = 1 << 50
    t.packetizer.REKEY_PACKETS = 1 << 50
    t.connect(username=USER, password=PASS)
    sftp = paramiko.SFTPClient.from_transport(t)
    return t, sftp


def fast_download(remote, local, name=""):
    sys.stdout.write(f"[start] {name}\n"); sys.stdout.flush()
    t0 = time.time()
    t, sftp = tuned_connect()
    try:
        sz = sftp.stat(remote).st_size
        sys.stdout.write(f"[{name}] remote size: {sz/1024**3:.2f} GB\n"); sys.stdout.flush()
        with sftp.file(remote, 'rb') as fr:
            fr.MAX_REQUEST_SIZE = 1 << 20   # 1 MB per SFTP read request
            fr.prefetch()
            with open(local, 'wb') as fw:
                downloaded = 0
                last_report = time.time()
                while True:
                    data = fr.read(1 << 20)
                    if not data:
                        break
                    fw.write(data)
                    downloaded += len(data)
                    if time.time() - last_report > 5:
                        dt = time.time() - t0
                        sys.stdout.write(f"[{name}] {downloaded/1024**3:.2f}/{sz/1024**3:.2f} GB "
                                         f"({100*downloaded/sz:.1f}%) {downloaded/1024**2/dt:.1f} MB/s\n")
                        sys.stdout.flush()
                        last_report = time.time()
        dt = time.time() - t0
        sys.stdout.write(f"[done] {name} {sz/1024**3:.2f} GB in {dt:.1f}s = {sz/1024**2/dt:.1f} MB/s\n")
        sys.stdout.flush()
    finally:
        sftp.close(); t.close()


# Parallel download — small file first, then big in parallel
sys.stdout.reconfigure(encoding="utf-8")

print(f"\n=== Step 1: small file (manifest) ===")
fast_download(*FILES[0], name="manifest")

print(f"\n=== Step 2: 3 chain files in parallel ===\n")
threads = []
for r, l in FILES[1:]:
    th = threading.Thread(target=fast_download, args=(r, l, os.path.basename(r)))
    th.start()
    threads.append(th)
for th in threads:
    th.join()

print("\n[All chain downloads complete]")
for r, l in FILES:
    if os.path.exists(l):
        sz = os.path.getsize(l) / 1024**3
        print(f"   {os.path.basename(l)}: {sz:.2f} GB")
    else:
        print(f"   {os.path.basename(l)}: MISSING")
