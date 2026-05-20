"""server_shutdown.py — 清理服务器临时文件,提示用户释放实例。

无法通过 SSH 真正释放 AutoDL 容器(需要 web UI 操作),
但可以:
  1. 杀掉残留下载进程
  2. 清理大文件 (zst 已下回本地可清,原 chain pt 留着,免得用户想再来一次)
  3. 输出"请去 web 释放实例"提示
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssh_run import run

sys.stdout.reconfigure(encoding="utf-8")

print("[1] 杀掉服务器上的下载/transformers 进程(防止占用)")
run("pkill -f modelscope ; pkill -f path_A_forward ; pkill -f per_token_capture ; sleep 1 ; echo killed")

print("\n[2] 删 zst 压缩文件(已下载本地,服务器留 .pt 备份)")
run("rm -f /root/autodl-tmp/chain_*.zst ; ls -lh /root/autodl-tmp/chain_*.pt /root/autodl-tmp/chain_manifest.json 2>/dev/null")

print("\n[3] 显示服务器磁盘使用")
run("df -h /root/autodl-tmp ; echo --- ; du -sh /root/autodl-tmp/* | sort -h")

print("\n" + "="*60)
print("⚠️  请去 AutoDL 控制台手动「释放实例」")
print("    SSH 内不能从容器内退订 — 那是 web 操作")
print("    (此脚本只清理了下载产物 + 杀了残留进程)")
print("="*60)
