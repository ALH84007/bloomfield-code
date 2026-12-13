"""dap_get.py -- capped, logged DAP2 subset reads from the NOSC Hyrax server.

Reads variables with an index constraint via the DAP2 `.dods` (binary) response, parsed by pydap-free
minimal decoder for Float32/UInt32 arrays. Every request: >=1 s spacing, 120 s timeout, size cap
(default 200 MB per request), and a running total cap (1 GB) kept in logs/transfer_total.txt.
No retries. Logs to logs/requests.log (no credentials are used or stored).
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "requests.log"
TOTAL = ROOT / "logs" / "transfer_total.txt"
BASE = "https://www.nosc.go.kr/opendap/"
UA = {"User-Agent": "BloomField-feasibility/0.1 (research; low-rate subset check)"}
PER_REQ_CAP = 200 * 2**20
TOTAL_CAP = 1 * 2**30


def _total() -> int:
    return int(TOTAL.read_text()) if TOTAL.exists() else 0


def _log(status, n, dt, url):
    with open(LOG, "a") as fh:
        fh.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\t{status}\t{n}B\t{dt:.1f}s\t{url}\n")


def fetch(url: str, cap: int = PER_REQ_CAP) -> bytes | None:
    if _total() >= TOTAL_CAP:
        raise RuntimeError("cumulative 1 GB test cap reached -- stop and report")
    time.sleep(1.0)
    t0, buf = time.time(), bytearray()
    try:
        with requests.get(url, headers=UA, timeout=120, stream=True) as r:
            status = r.status_code
            for chunk in r.iter_content(1 << 20):
                buf += chunk
                if len(buf) > cap:
                    status = f"ABORT>cap {cap}B"
                    break
    except Exception as e:  # noqa: BLE001
        status = f"ERR {type(e).__name__}: {e}"[:200]
    TOTAL.write_text(str(_total() + len(buf)))
    _log(status, len(buf), time.time() - t0, url)
    return bytes(buf) if status == 200 else None


def _decode_dods(raw: bytes):
    """Minimal DAP2 binary decoder for a .dods reply of one or more Float32/UInt32 arrays."""
    i = raw.find(b"\nData:\n")
    dds, data = raw[:i].decode(), raw[i + 7:]
    decl = re.findall(r"(Float32|UInt32|Int32|Float64)\s+([\w/]+)((?:\[[^\]]+\])+);", dds)
    out, off = {}, 0
    for typ, name, dims in decl:
        shape = [int(x.split("=")[-1].strip()) for x in re.findall(r"\[([^\]]+)\]", dims)]
        n = int(np.prod(shape))
        n1, n2 = np.frombuffer(data[off:off + 8], ">u4"); off += 8
        assert n1 == n == n2, (name, n1, n, n2)
        dt = {"Float32": ">f4", "UInt32": ">u4", "Int32": ">i4", "Float64": ">f8"}[typ]
        sz = np.dtype(dt).itemsize * n
        out[name.split("/")[-1]] = np.frombuffer(data[off:off + sz], dt).reshape(shape).astype(dt[1:])
        off += sz
    return out


def subset(path: str, variables: list[str], r0, r1, c0, c1, step=1, cap=PER_REQ_CAP):
    ce = ",".join(f"{v}[{r0}:{step}:{r1}][{c0}:{step}:{c1}]" for v in variables)
    raw = fetch(BASE + path + ".dods?" + ce, cap)
    return None if raw is None else _decode_dods(raw)
