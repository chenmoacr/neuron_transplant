"""fast_download_v3.py — 3 并行下载 zstd 压缩文件,sftp.get() 流式管理"""
import os, sys, time, threading
import paramiko

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"

OUT_DIR = r"J:\amr\neuron_transplant\outputs"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    ("/root/autodl-tmp/chain_manifest.json",             os.path.join(OUT_DIR, "chain_manifest.json")),
    ("/root/autodl-tmp/chain_code_lc_gemini.pt.zst",     os.path.join(OUT_DIR, "chain_code_lc_gemini.pt.zst")),
    ("/root/autodl-tmp/chain_thought_synth_html.pt.zst", os.path.join(OUT_DIR, "chain_thought_synth_html.pt.zst")),
    ("/root/autodl-tmp/chain_code_html_gemini.pt.zst",   os.path.join(OUT_DIR, "chain_code_html_gemini.pt.zst")),
]


def tuned_connect():
    t = paramiko.Transport((HOST, PORT))
    t.default_window_size = 32 * 1024 * 1024
    t.packetizer.REKEY_BYTES = 1 << 50
    t.packetizer.REKEY_PACKETS = 1 << 50
    t.connect(username=USER, password=PASS)
    sftp = paramiko.SFTPClient.from_transport(t)
    return t, sftp


def dl(remote, local, name):
    sys.stdout.write(f"[{name}] start\n"); sys.stdout.flush()
    t0 = time.time()
    t, sftp = tuned_connect()
    try:
        sz = sftp.stat(remote).st_size
        state = {"last_t": time.time(), "last_b": 0}
        def progress(done, total):
            now = time.time()
            if now - state["last_t"] > 10:
                rate = (done - state["last_b"]) / (now - state["last_t"]) / 1024**2
                pct = 100 * done / total
                sys.stdout.write(f"[{name}] {done/1024**3:.2f}/{total/1024**3:.2f} GB ({pct:.1f}%) {rate:.1f} MB/s\n")
                sys.stdout.flush()
                state["last_t"] = now
                state["last_b"] = done
        sftp.get(remote, local, callback=progress)
        dt = time.time() - t0
        sys.stdout.write(f"[{name}] DONE {sz/1024**3:.2f} GB in {dt/60:.1f} min = {sz/1024**2/dt:.1f} MB/s\n")
        sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"[{name}] FAIL: {type(e).__name__}: {e}\n")
        sys.stdout.flush()
    finally:
        sftp.close(); t.close()


sys.stdout.reconfigure(encoding="utf-8")
start = time.time()

# manifest 第一个跑(小)
print("[step 1] manifest")
dl(*FILES[0], name="manifest")

# 3 并行
print("\n[step 2] 3 parallel zst files")
threads = []
for remote, local in FILES[1:]:
    th = threading.Thread(target=dl, args=(remote, local, os.path.basename(local)))
    th.start()
    threads.append(th)
for th in threads:
    th.join()

total = time.time() - start
print(f"\n[ALL DONE] total wall time: {total/60:.1f} min")
for remote, local in FILES:
    if os.path.exists(local):
        sz = os.path.getsize(local) / 1024**3
        print(f"   {os.path.basename(local)}: {sz:.2f} GB")
    else:
        print(f"   {os.path.basename(local)}: MISSING")
