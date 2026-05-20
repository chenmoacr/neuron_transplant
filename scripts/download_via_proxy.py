"""download_via_proxy.py — 通过本地软路由混合代理 192.168.100.1:7893 下载 AutoDL fs 直链

测试单文件速度,看是否比直连快。HTTP 代理优先,失败退回 SOCKS5。
"""
import os, sys, time
import requests

PROXY_HTTP = "http://192.168.100.1:7893"
URL = "https://region-bjb1-fs-2.autodl.com:7010/api/v1/file_storage/download/file/014a9c13-795e-45fa-9f3d-19393e7c0c77?auth=eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1aWQiOjU3NTY0OSwidXVpZCI6IjI2MDZiYThkLWQ5MTQtNGFkYS1hZjZlLWY5NzUwYmJmZTc5ZCIsInRlbmFudCI6ImF1dG9kbCJ9.dqjjC96p3mVGUVSfnfbVucfRZFiXzgqlubkGn0sVyN8zc645vknnnYbP9jzAE1SPegnExmsAIcC64fxx_UWXiQ"

OUT = r"J:\amr\neuron_transplant\outputs\chain_code_lc_gemini.pt.zst"

sys.stdout.reconfigure(encoding="utf-8")
proxies = {"http": PROXY_HTTP, "https": PROXY_HTTP}

print(f"Testing proxy {PROXY_HTTP}...")
t0 = time.time()
try:
    r = requests.get(URL, proxies=proxies, stream=True, verify=False, timeout=30)
    print(f"  status: {r.status_code}")
    total = int(r.headers.get("Content-Length", 0))
    print(f"  size: {total/1024**3:.2f} GB")
    print(f"  start streaming...")

    downloaded = 0
    last_t = time.time()
    last_b = 0
    chunk_size = 1 << 20  # 1 MB chunks
    with open(OUT, "wb") as f:
        for chunk in r.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_t > 5:
                    rate = (downloaded - last_b) / (now - last_t) / 1024**2
                    pct = 100 * downloaded / total if total else 0
                    eta = (total - downloaded) / max((downloaded - last_b) / (now - last_t), 1) / 60
                    print(f"  {downloaded/1024**3:.2f}/{total/1024**3:.2f} GB ({pct:.1f}%) {rate:.1f} MB/s  ETA {eta:.1f} min", flush=True)
                    last_t = now
                    last_b = downloaded
    dt = time.time() - t0
    actual = os.path.getsize(OUT)
    rate = actual / 1024**2 / dt
    print(f"\n[DONE] {actual/1024**3:.2f} GB in {dt/60:.1f} min = {rate:.1f} MB/s")
except Exception as e:
    print(f"FAIL: {type(e).__name__}: {e}")
