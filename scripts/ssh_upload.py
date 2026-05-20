"""Upload file/dir to remote via SFTP."""
import sys, os, paramiko

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"


def upload(local, remote):
    sys.stdout.reconfigure(encoding="utf-8")
    local = os.path.abspath(local).replace("\\", "/")
    print(f"local: {local} (size {os.path.getsize(local):,})")
    print(f"remote: {remote}")
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    sftp = cli.open_sftp()
    # ensure remote dir
    rdir = os.path.dirname(remote)
    parts = [p for p in rdir.split("/") if p]
    cum = ""
    for p in parts:
        cum = cum + "/" + p
        try:
            sftp.stat(cum)
            print(f"  dir exists: {cum}")
        except IOError:
            sftp.mkdir(cum)
            print(f"  mkdir: {cum}")
    # upload
    with open(local, "rb") as f:
        data = f.read()
    with sftp.file(remote, "wb") as fr:
        fr.write(data)
    sz = sftp.stat(remote).st_size
    print(f"uploaded → {remote}  ({sz:,} bytes)")
    sftp.close(); cli.close()


if __name__ == "__main__":
    upload(sys.argv[1], sys.argv[2])
