"""Quick SSH helper for AutoDL. Run commands on remote, print output."""
import sys, paramiko, time

HOST = "connect.bjb1.seetacloud.com"
PORT = 26301
USER = "root"
PASS = "l5Sr5Vv8G448"


def run(cmds, timeout=60):
    """cmds: list of commands (will be joined with \\n)"""
    if isinstance(cmds, str):
        cmds = [cmds]
    cmd = " && ".join(cmds) if len(cmds) > 1 else cmds[0]
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)
    print(f"$ {cmd[:200]}{'...' if len(cmd)>200 else ''}", flush=True)
    stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout, get_pty=False, bufsize=-1)
    # 阻塞读全部
    out_chunks = []
    err_chunks = []
    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            out_chunks.append(stdout.channel.recv(65536).decode("utf-8", errors="replace"))
        if stdout.channel.recv_stderr_ready():
            err_chunks.append(stdout.channel.recv_stderr(65536).decode("utf-8", errors="replace"))
        time.sleep(0.05)
    # 收尾
    while stdout.channel.recv_ready():
        out_chunks.append(stdout.channel.recv(65536).decode("utf-8", errors="replace"))
    while stdout.channel.recv_stderr_ready():
        err_chunks.append(stdout.channel.recv_stderr(65536).decode("utf-8", errors="replace"))
    out = "".join(out_chunks)
    err = "".join(err_chunks)
    print(out, end="" if out.endswith("\n") else "\n")
    if err.strip():
        print(f"--- stderr ---\n{err}", flush=True)
    cli.close()


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        # default: probe system info
        run("uname -a && cat /etc/os-release | head -5 && echo --- && nvidia-smi -L && echo --- && df -h | head -15 && echo --- && free -h")
