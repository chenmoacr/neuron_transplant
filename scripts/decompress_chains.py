"""decompress_chains.py — 本地用 zstd 并行解压 3 个 chain.pt.zst → chain.pt"""
import os, sys, time, subprocess, threading

OUT_DIR = r"J:\amr\neuron_transplant\outputs"
ZSTD_EXE = r"D:\ProgramData\anaconda3\Library\bin\zstd.exe"

FILES = [
    "chain_code_lc_gemini.pt.zst",
    "chain_thought_synth_html.pt.zst",
    "chain_code_html_gemini.pt.zst",
]


def decompress(zst):
    src = os.path.join(OUT_DIR, zst)
    if not os.path.exists(src):
        print(f"[{zst}] MISSING")
        return
    dst = src[:-4]   # 去掉 .zst
    if os.path.exists(dst):
        print(f"[{zst}] target {os.path.basename(dst)} 已存在,删 .zst 跳过")
        os.remove(src)
        return
    print(f"[{zst}] decompress start...")
    t0 = time.time()
    r = subprocess.run([ZSTD_EXE, "-d", "-T0", "-f", src], capture_output=True, text=True)
    if r.returncode == 0:
        sz = os.path.getsize(dst) / 1024**3
        dt = time.time() - t0
        print(f"[{zst}] OK -> {os.path.basename(dst)}  {sz:.2f} GB in {dt:.1f}s")
        os.remove(src)   # 删压缩文件省空间
    else:
        print(f"[{zst}] FAIL {r.returncode}: {r.stderr[:200]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"=== Decompress 3 chain files in parallel ===")
    threads = []
    for zst in FILES:
        th = threading.Thread(target=decompress, args=(zst,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    print("\n[All decompressed]")
    for zst in FILES:
        pt = os.path.join(OUT_DIR, zst[:-4])
        if os.path.exists(pt):
            print(f"   {os.path.basename(pt)}: {os.path.getsize(pt)/1024**3:.2f} GB")
