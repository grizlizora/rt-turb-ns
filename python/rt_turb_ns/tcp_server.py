"""Real local TCP binary-framing server (`RTNS` protocol, zero JSON in hot loop)."""

from __future__ import annotations

import socket
import socketserver
import struct
from typing import Any

import numpy as np

from rt_turb_ns import _core

# Request packet (32B): magic(4s="RTNQ") + nx(I) + ny(I) + nz(I) + steps(I) + seed(Q) + re(d) -> 36B
REQ_FMT = "<4sIIIIQd"
REQ_SIZE = struct.calcsize(REQ_FMT)
# Metrics trailer (32B): energy(d) + helicity(d) + enstrophy(d) + div_inf(d)
METRICS_FMT = "<dddd"
METRICS_SIZE = struct.calcsize(METRICS_FMT)


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Unexpected EOF on RTNS TCP stream")
        buf.extend(chunk)
    return bytes(buf)


class _RtnsRequestHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        raw = _recv_exact(self.request, REQ_SIZE)
        magic, nx, ny, nz, steps, seed, reynolds = struct.unpack(REQ_FMT, raw)
        if magic != b"RTNQ":
            return
        solver = _core.RtTurbSolver(int(nx), int(ny), int(nz), float(reynolds), int(seed))
        rep: dict[str, Any] = {}
        for _ in range(max(1, int(steps))):
            rep = dict(solver.step_macro())
        hdr = bytes(solver.frame_header_bytes())
        metrics = struct.pack(
            METRICS_FMT,
            float(rep["energy"]),
            float(rep["helicity"]),
            float(rep["enstrophy"]),
            float(rep["div_inf"]),
        )
        vel_bytes = memoryview(np.asarray(solver, dtype=np.float64)).tobytes()
        self.request.sendall(hdr + metrics + vel_bytes)


class RtnsTcpServer(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        super().__init__((host, port), _RtnsRequestHandler)

    @property
    def bound_endpoint(self) -> tuple[str, int]:
        addr = self.server_address
        host_raw = addr[0]
        host = host_raw.decode("utf-8") if isinstance(host_raw, (bytes, bytearray)) else str(host_raw)
        return host, int(addr[1])


def query_rtns_tcp(
    host: str, port: int, nx: int = 4, ny: int = 4, nz: int = 4, steps: int = 2, reynolds: float = 1600.0, seed: int = 42
) -> dict[str, Any]:
    """Send binary RTNQ solve request and unpack binary RTNS header + metrics + velocity array."""
    req = struct.pack(REQ_FMT, b"RTNQ", nx, ny, nz, steps, seed, reynolds)
    with socket.create_connection((host, port), timeout=5.0) as sock:
        sock.sendall(req)
        hdr = _recv_exact(sock, 36)
        magic, n_ch, step_idx, gnx, gny, gnz, payload_len = struct.unpack("<4sIQIIIQ", hdr)
        if magic != b"RTNS":
            raise ValueError(f"Invalid RTNS response magic: {magic!r}")
        energy, helicity, enstrophy, div_inf = struct.unpack(METRICS_FMT, _recv_exact(sock, METRICS_SIZE))
        vel_raw = _recv_exact(sock, int(payload_len))
    vel = np.frombuffer(vel_raw, dtype="<f8").reshape(int(n_ch), int(gnx), int(gny), int(gnz))
    return {
        "step": int(step_idx),
        "shape": (int(n_ch), int(gnx), int(gny), int(gnz)),
        "energy": energy,
        "helicity": helicity,
        "enstrophy": enstrophy,
        "div_inf": div_inf,
        "velocity": vel,
    }
