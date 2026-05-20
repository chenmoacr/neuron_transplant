"""upload_pathA.py — 上传 8 个 QA 文件 + path_A 脚本到新服务器"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssh_upload import upload

files = [
    ("J:/amr/amr_wtf/data/claudeopusQA01.json",                      "/root/autodl-tmp/qa_data/claudeopusQA01.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA02.json",                      "/root/autodl-tmp/qa_data/claudeopusQA02.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA03.json",                      "/root/autodl-tmp/qa_data/claudeopusQA03.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA04.json",                      "/root/autodl-tmp/qa_data/claudeopusQA04.json"),
    ("J:/amr/amr_wtf/data/claudeopusQA05.json",                      "/root/autodl-tmp/qa_data/claudeopusQA05.json"),
    ("J:/amr/amr_wtf/data/gemini_3_flash_preview_code_qa_01.json",   "/root/autodl-tmp/qa_data/gemini_3_flash_preview_code_qa_01.json"),
    ("J:/amr/amr_wtf/data/gemini_3_flash_preview_code_qa_02.json",   "/root/autodl-tmp/qa_data/gemini_3_flash_preview_code_qa_02.json"),
    ("J:/amr/amr_wtf/data/synthetic_thought_qa01.json",              "/root/autodl-tmp/qa_data/synthetic_thought_qa01.json"),
    ("J:/amr/neuron_transplant/scripts/server_23_path_A_forward.py", "/root/autodl-tmp/path_A_forward.py"),
]
for local, remote in files:
    try:
        upload(local, remote)
    except Exception as e:
        print(f"FAIL {local}: {e}")
print("DONE")
