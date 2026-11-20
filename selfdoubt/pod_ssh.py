"""Read one pod's JSON (RunPod REST v1 or v2) on stdin; print "<public ip> <public port>" for ssh (private port 22),
or an empty line while there is none. Used by selfdoubt/pod_launch.sh."""
import ipaddress
import json
import sys


def ssh_of(d):
    m, ip = d.get("portMappings") or {}, d.get("publicIp")              # v1
    if ip and m.get("22"):
        return f"{ip} {m['22']}"
    for p in (d.get("runtime") or {}).get("ports") or []:                 # v2: runtime.ports[] {private, public, type, ip}
        ip = p.get("ip")
        if str(p.get("private")) != "22" or not p.get("public") or not ip:
            continue
        try:
            if ipaddress.ip_address(ip).is_private:
                continue
        except ValueError:
            continue
        return f"{ip} {p['public']}"
    return ""


if __name__ == "__main__":
    print(ssh_of(json.load(sys.stdin)))
