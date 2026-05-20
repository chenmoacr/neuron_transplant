"""Upload all 8 QA files + the multi_qa script."""
import os, sys, paramiko

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssh_upload import upload

# 上传 8 个 QA(GB01 已传过, 但重传无害)
files = [
    ("J:/amr/amr_wtf/data/claudeopusQA01.json",                      "/root/autodl-tmp/qa_data/claudeopusQA01.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA02.json",                      "/root/autodl-tmp/qa_data/claudeopusQA02.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA03.json",                      "/root/autodl-tmp/qa_data/claudeopusQA03.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA04.json",                      "/root/autodl-tmp/qa_data/claudeopusQA04.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA05.json",                      "/root/autodl-tmp/qa_data/claudeopusQA05.json"),
    ("J:/amr/amr_wtf/data/gemini_3_flash_preview_code_qa_01.json",   "/root/autodl-tmp/qa_data/gemini_3_flash_preview_code_qa_01.json"),
    ("J:/amr/amr_wtf/data/gemini_3_flash_preview_code_qa_02.json",   "/root/autodl-tmp/qa_data/gemini_3_flash_preview_code_qa_02.json"),
    ("J:/amr/amr_wtf/data/synthetic_thought_qa01.json",              "/root/autodl-tmp/qa_data/synthetic_thought_qa01.json"),
    # GB01 已存在,但确保最新
    ("J:/amr/amr_wtf/data/gemma_TargetedDrugs/gemma_code_GB01.json", "/root/autodl-tmp/qa_data/gemma_code_GB01.json"),
    # 脚本
    ("J:/amr/neuron_transplant/scripts/server_17_multi_qa_forward.py", "/root/autodl-tmp/multi_qa_forward.py"),
]
for local, remote in files:
    try:
        upload(local, remote)
    except Exception as e:
        print(f"FAIL {local}: {e}")
