"""Upload each completed 7B file, verify it on the server, then publish READY.json."""
import getpass
import hashlib
import json
import msvcrt
from pathlib import Path
import sys
import time

from stage_qwen7b import LOCAL, META, REMOTE, REV, command, digest, ssh_open, valid


def upload(source, expected, client):
    dest = REMOTE + "/" + source.name
    sftp = client.open_sftp()
    try:
        try:
            if sftp.stat(dest).st_size != source.stat().st_size:
                raise RuntimeError(f"Existing remote complete file differs: {source.name}")
            if command(client, "sha256sum " + dest).split()[0] != expected:
                raise RuntimeError(f"Existing remote complete hash differs: {source.name}")
            return
        except FileNotFoundError:
            pass
        temp = dest + ".uploading"
        try:
            pos = sftp.stat(temp).st_size
        except FileNotFoundError:
            pos = 0
        assert pos <= source.stat().st_size
        print("upload", source.name, "offset", pos, flush=True)
        with source.open("rb") as reader, sftp.open(temp, "ab" if pos else "wb") as writer:
            writer.set_pipelined(True)
            reader.seek(pos)
            for block in iter(lambda: reader.read(1024 * 1024), b""):
                writer.write(block)
        if command(client, "sha256sum " + temp).split()[0] != expected:
            sftp.rename(temp, temp + ".mismatch-" + str(time.time_ns()))
            raise OSError(f"Transfer hash differs for {source.name}; original retained")
        sftp.rename(temp, dest)
        print("verified remote", source.name, flush=True)
    finally:
        sftp.close()


def main():
    secret = getpass.getpass() if sys.stdin.isatty() else sys.stdin.readline().rstrip("\r\n")
    assert secret
    with (LOCAL / "upload.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        meta = json.loads(META.read_text())
        assert meta["sha"] == REV
        ordered = sorted((x for x in meta["siblings"] if x["rfilename"] != ".gitattributes"),
                         key=lambda x: x["size"] > 100 * 1024 * 1024)
        client = ssh_open(secret)
        try:
            command(client, "mkdir -p " + REMOTE)
            all_files = [entry["rfilename"] for entry in ordered]
            entries = {entry["rfilename"]: entry for entry in ordered}
            for name in all_files + ["official-metadata.json", "trigger-evidence.json", "verified-manifest.json"]:
                source = LOCAL / name
                while not source.is_file():
                    time.sleep(8)
                entry = entries.get(name)
                if entry and not valid(source, entry):
                    raise RuntimeError(f"Local {name} failed official hash check")
                expected = entry["lfs"]["sha256"] if entry and entry.get("lfs") else digest(source)
                for attempt in range(10):
                    try:
                        upload(source, expected, client)
                        break
                    except (OSError, EOFError) as error:
                        print("transfer retry", name, type(error).__name__, flush=True)
                        if attempt == 9:
                            raise
                        client.close()
                        time.sleep(5)
                        client = ssh_open(secret)
            manifest = json.loads((LOCAL / "verified-manifest.json").read_text())
            manifest.update(remote_verified=True, remote_path=REMOTE)
            sftp = client.open_sftp()
            payload = json.dumps(manifest, indent=2).encode()
            try:
                with sftp.open(REMOTE + "/READY.json", "rb") as existing:
                    assert existing.read() == payload
            except FileNotFoundError:
                with sftp.open(REMOTE + "/READY.json.uploading", "wb") as stream:
                    stream.write(payload)
                sftp.rename(REMOTE + "/READY.json.uploading", REMOTE + "/READY.json")
            sftp.close()
            print("READY verified", flush=True)
        finally:
            client.close()


if __name__ == "__main__":
    main()
