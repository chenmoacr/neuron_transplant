"""fast_download_v2.py — tuned window + sftp.get() (paramiko 自带的优化流式), 顺序下"""
import os, sys, time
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
    t.default_window_size = 32 * 1024 * 1024   # 32 MB SSH window
    t.packetizer.REKEY_BYTES = 1 << 50
    t.packetizer.REKEY_PACKETS = 1 << 50
    t.connect(username=USER, password=PASS)
    sftp = paramiko.SFTPClient.from_transport(t)
    return t, sftp


sys.stdout.reconfigure(encoding="utf-8")
total_start = time.time()
total_bytes = 0

for remote, local in FILES:
    name = os.path.basename(remote)
    print(f"\n=== {name} ===", flush=True)
    t0 = time.time()
    t, sftp = tuned_connect()
    try:
        sz = sftp.stat(remote).st_size
        print(f"  size: {sz/1024**3:.2f} GB", flush=True)
        last_report = time.time()
        last_bytes = 0
        def progress(done, total):
            global last_report, last_bytes
            now = time.time()
            if now - last_report > 5:
                rate = (done - last_bytes) / (now - last_report) / 1024**2
                pct = 100 * done / total
                eta = (total - done) / max((done - last_bytes) / (now - last_report), 1) / 60
                print(f"  {done/1024**3:.2f}/{total/1024**3:.2f} GB ({pct:.1f}%) "
                      f"speed={rate:.1f} MB/s  ETA={eta:.1f} min", flush=True)
                last_report = now
                last_bytes = done
        sftp.get(remote, local, callback=progress)
        dt = time.time() - t0
        actual = os.path.getsize(local)
        rate = actual / 1024**2 / dt
        total_bytes += actual
        print(f"  done: {actual/1024**3:.2f} GB in {dt:.1f}s = {rate:.1f} MB/s", flush=True)
    finally:
        sftp.close(); t.close()

total_dt = time.time() - total_start
print(f"\n[All done] total {total_bytes/1024**3:.2f} GB in {total_dt/60:.1f} min "
      f"= {total_bytes/1024**2/total_dt:.1f} MB/s avg")
