"""download_chains.py — 顺序下载 3 个 chain pt 文件到本地"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssh_download import download

OUT_DIR = r"J:\amr\neuron_transplant\outputs"
os.makedirs(OUT_DIR, exist_ok=True)

files = [
    ("/root/autodl-tmp/chain_code_lc_gemini.pt",     os.path.join(OUT_DIR, "chain_code_lc_gemini.pt")),
    ("/root/autodl-tmp/chain_thought_synth_html.pt", os.path.join(OUT_DIR, "chain_thought_synth_html.pt")),
    ("/root/autodl-tmp/chain_code_html_gemini.pt",   os.path.join(OUT_DIR, "chain_code_html_gemini.pt")),
    ("/root/autodl-tmp/chain_manifest.json",         os.path.join(OUT_DIR, "chain_manifest.json")),
]

for remote, local in files:
    print(f"\n=== {os.path.basename(remote)} ===")
    t0 = time.time()
    try:
        download(remote, local)
        sz = os.path.getsize(local) / 1024**3
        dt = time.time() - t0
        print(f"   {sz:.2f} GB in {dt:.1f}s = {sz*1024/dt:.1f} MB/s")
    except Exception as e:
        print(f"   FAIL: {e}")
print("\n[All done]")
