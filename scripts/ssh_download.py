"""SFTP download from remote to local."""
import sys, os, paramiko

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"


def download(remote, local):
    sys.stdout.reconfigure(encoding="utf-8")
    local = os.path.abspath(local).replace("\\", "/")
    os.makedirs(os.path.dirname(local), exist_ok=True)
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    sftp = cli.open_sftp()
    sftp.get(remote, local)
    sz = os.path.getsize(local)
    print(f"downloaded {remote} → {local}  ({sz:,} bytes)")
    sftp.close(); cli.close()


if __name__ == "__main__":
    download(sys.argv[1], sys.argv[2])
