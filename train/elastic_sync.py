"""Elastic multi-container weight synchronization (DiLoCo / Streaming DiLoCo / Local-SGD).

Bypasses single-container CPU limits (e.g. Modal's 64-core cap) by allowing N independent
GPU containers (each with 32-64 dedicated physical CPU cores) to train one unified Bopl RL
policy over persistent TCP connections (e.g. Modal `modal.forward(port, unencrypted=True)`).

Supports two synchronization modes (both guarantee bit-exact sha256 identity across all ranks):
  - sync      : exact zero-staleness K-step barrier (FedAvg or DiLoCo Nesterov outer momentum)
  - pipelined : 1-round overlapped Streaming DiLoCo (sends round r delta on a background thread
                while the GPU trains round r+1 updates, hiding TCP & barrier latency completely
                with zero gradient double-counting)

Wire protocol (little-endian):
  Auth handshake: 4B magic b"BPLC" + 32B shared token
  Frame header:   4B magic b"BPLC" + 4B msg_type + 4B rank + 4B round_id + 4B dtype + 4B scale_f32 + 8B n_bytes (32 bytes total)
  Messages:
    MSG_HELLO (1): worker -> server (rank, initial fp32 weights);
                   server -> worker (exact initial w_global fp32; optionally waits at hello barrier so all ranks start together)
    MSG_SYNC  (2): worker -> server (round_id, delta in fp32 / dynamic-scaled fp16s / block-scaled int8s);
                   server -> worker (round_id, quantized outer_step applied identically on server & every worker -> bit-exact sha256)
    MSG_BYE   (3): worker -> server (clean exit; removes rank from future barriers)
"""
from __future__ import annotations

import hashlib
import os
import socket
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

MAGIC = b"BPLC"
HDR_FMT = "<4sIIIIfQ"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 32 bytes

MSG_HELLO = 1
MSG_SYNC = 2
MSG_BYE = 3

DTYPE_FP32 = 0
DTYPE_FP16S = 1   # dynamic-scaled float16: val = fp16 * scale (full 10-bit float mantissa, 2x smaller)
DTYPE_INT8S = 2   # per-4096-block symmetric int8: 4x smaller wire bytes (~4.1 MB for h=512)
INT8_BLOCK = 4096


def _dtype_code(name: str) -> int:
    name = name.lower().strip()
    if name == "fp16s":
        return DTYPE_FP16S
    if name == "int8s":
        return DTYPE_INT8S
    if name == "fp32":
        return DTYPE_FP32
    raise ValueError(f"Unknown sync dtype {name!r}; expected fp32|fp16s|int8s")


def _configure_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 8 * 1024 * 1024)
        except OSError:
            pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r <= 0:
            raise ConnectionError(f"socket closed after {got}/{n} bytes")
        got += r
    return bytes(buf)


def _send_frame(
    sock: socket.socket,
    msg_type: int,
    rank: int,
    round_id: int,
    dtype: int,
    scale: float,
    payload: bytes | memoryview,
) -> None:
    hdr = struct.pack(HDR_FMT, MAGIC, msg_type, rank, round_id, dtype, float(scale), len(payload))
    sock.sendall(hdr)
    if payload:
        sock.sendall(payload)


def _recv_frame(sock: socket.socket) -> tuple[int, int, int, int, float, bytes]:
    raw = _recv_exact(sock, HDR_SIZE)
    magic, msg_type, rank, round_id, dtype, scale, n_bytes = struct.unpack(HDR_FMT, raw)
    if magic != MAGIC:
        raise ValueError(f"bad frame magic {magic!r}")
    payload = _recv_exact(sock, n_bytes)
    return msg_type, rank, round_id, dtype, scale, payload


def _encode_delta(delta: np.ndarray, dtype_code: int) -> tuple[int, float, bytes]:
    n = delta.size
    if dtype_code == DTYPE_FP16S:
        if n == 0:
            return DTYPE_FP16S, 1.0, b""
        peak = float(np.max(np.abs(delta)))
        if peak == 0.0:
            return DTYPE_FP16S, 1.0, np.zeros(n, dtype=np.float16).tobytes()
        # Scale peak to 32768.0 (safely below fp16 max 65504) while preserving full 10-bit
        # floating-point mantissa across 5+ orders of magnitude with zero integer rounding.
        scale = peak / 32768.0
        q = (delta * np.float32(1.0 / scale)).astype(np.float16)
        return DTYPE_FP16S, scale, q.tobytes()
    if dtype_code == DTYPE_INT8S:
        if n == 0:
            return DTYPE_INT8S, 1.0, struct.pack("<I", 0)
        pad = (-n) % INT8_BLOCK
        arr = np.pad(delta, (0, pad)) if pad else delta
        blocks = arr.reshape(-1, INT8_BLOCK)
        scales = (np.max(np.abs(blocks), axis=1) / np.float32(127.0)).astype(np.float32)
        inv = np.where(scales > 0.0, np.float32(1.0) / np.where(scales > 0.0, scales, np.float32(1.0)), np.float32(0.0))
        q = np.rint(blocks * inv[:, None]).clip(-127.0, 127.0).astype(np.int8)
        header = struct.pack("<II", n, blocks.shape[0])
        return DTYPE_INT8S, 1.0, header + scales.tobytes() + q.tobytes()
    return DTYPE_FP32, 1.0, np.ascontiguousarray(delta, dtype=np.float32).tobytes()


def _decode_delta(payload: bytes, dtype_code: int, scale: float) -> np.ndarray:
    if dtype_code == DTYPE_FP16S:
        if not payload:
            return np.empty(0, dtype=np.float32)
        return np.frombuffer(payload, dtype=np.float16).astype(np.float32) * np.float32(scale)
    if dtype_code == DTYPE_INT8S:
        n, n_blocks = struct.unpack_from("<II", payload, 0)
        if n == 0:
            return np.empty(0, dtype=np.float32)
        s_off = 8
        q_off = s_off + n_blocks * 4
        scales = np.frombuffer(payload, dtype=np.float32, count=n_blocks, offset=s_off)
        q = np.frombuffer(payload, dtype=np.int8, count=n_blocks * INT8_BLOCK, offset=q_off).reshape(n_blocks, INT8_BLOCK)
        out = (q.astype(np.float32) * scales[:, None]).reshape(-1)
        return out[:n].copy()
    return np.frombuffer(payload, dtype=np.float32).copy()


class SyncServer:
    """Multi-container barrier & DiLoCo/FedAvg aggregator with in-place FP32 accumulation."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 29500,
        world_size: int,
        token: str,
        dtype: str = "fp16s",
        outer_lr: float = 1.0,
        outer_mom: float = 0.0,
        ema_decay: float = 0.9995,
        barrier_timeout_s: float = 120.0,
        hello_barrier: bool = True,
        hello_timeout_s: float = 300.0,
    ) -> None:
        self.host = host
        self.port = port
        self.world_size = world_size
        self.token = token.encode()[:32].ljust(32, b"\x00")
        self.dtype_code = _dtype_code(dtype)
        self.outer_lr = float(outer_lr)
        self.outer_mom = float(outer_mom)
        self.ema_decay = float(ema_decay)
        self.barrier_timeout_s = float(barrier_timeout_s)
        self.hello_barrier = bool(hello_barrier)
        self.hello_timeout_s = float(hello_timeout_s)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False

        self.w_global: Optional[np.ndarray] = None
        self.w_ema: Optional[np.ndarray] = None
        self.outer_buf: Optional[np.ndarray] = None
        self._round_sum: Optional[np.ndarray] = None
        self._round_ranks: set[int] = set()

        self.active_ranks: set[int] = set()
        self.seen_ranks: set[int] = set()
        self.done_ranks: set[int] = set()
        self._hello_released = not self.hello_barrier or self.world_size <= 1
        self._hello_first_t: Optional[float] = None

        # Per-round barrier state
        self.cur_round = 1
        self.round_reply: dict[int, tuple[int, float, bytes]] = {}
        self.rounds_completed = 0
        self.round_times_ms: list[float] = []
        self._round_first_t: Optional[float] = None

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(max(64, world_size * 4))
        self.bound_port = self._srv.getsockname()[1]

    def _finish_round_locked(self, rid: int) -> None:
        n_arrived = len(self._round_ranks)
        avg_delta = self._round_sum * np.float32(1.0 / max(1, n_arrived))
        if self.outer_mom > 0.0:
            if self.outer_buf is None:
                self.outer_buf = np.zeros_like(avg_delta, dtype=np.float32)
            # Nesterov outer momentum (DiLoCo)
            self.outer_buf *= np.float32(self.outer_mom)
            self.outer_buf += avg_delta
            step = (self.outer_buf * np.float32(self.outer_mom) + avg_delta) * np.float32(self.outer_lr)
        elif self.outer_lr != 1.0:
            step = avg_delta * np.float32(self.outer_lr)
        else:
            step = avg_delta

        # Quantize outer step once, then apply identical dequantized step to server & all workers
        # so every worker's w_global stays bit-for-bit identical (sha256 match).
        out_dtype, out_scale, out_bytes = _encode_delta(step, self.dtype_code)
        exact_step = _decode_delta(out_bytes, out_dtype, out_scale)
        self.w_global += exact_step
        if self.w_ema is not None:
            self.w_ema *= self.ema_decay
            self.w_ema += (1.0 - self.ema_decay) * self.w_global.astype(np.float64)

        self.round_reply[rid] = (out_dtype, out_scale, out_bytes)
        for old in list(self.round_reply.keys()):
            if old < rid - 4:
                del self.round_reply[old]
        self._round_ranks.clear()
        self.cur_round = rid + 1
        self.rounds_completed += 1
        if self._round_first_t is not None:
            self.round_times_ms.append((time.perf_counter() - self._round_first_t) * 1000.0)
            self._round_first_t = None
        self._cond.notify_all()

    def _handle_client(self, conn: socket.socket) -> None:
        _configure_socket(conn)
        rank = -1
        try:
            auth = _recv_exact(conn, 36)
            if auth[:4] != MAGIC or auth[4:] != self.token:
                return
            msg_type, rank, _, dtype, _, payload = _recv_frame(conn)
            if msg_type != MSG_HELLO:
                return
            init_w = np.frombuffer(payload, dtype=np.float32).copy()
            with self._cond:
                if self.w_global is None:
                    self.w_global = init_w
                    self.w_ema = init_w.astype(np.float64)
                    self._round_sum = np.zeros_like(init_w, dtype=np.float32)
                self.active_ranks.add(rank)
                self.seen_ranks.add(rank)
                if self._hello_first_t is None:
                    self._hello_first_t = time.perf_counter()
                if not self._hello_released and len(self.seen_ranks) >= self.world_size:
                    self._hello_released = True
                    self._cond.notify_all()
                elif not self._hello_released:
                    deadline = self._hello_first_t + self.hello_timeout_s
                    while not self._hello_released and not self._stop:
                        rem = deadline - time.perf_counter()
                        if rem <= 0:
                            self._hello_released = True
                            self._cond.notify_all()
                            break
                        self._cond.wait(timeout=min(rem, 1.0))
                w_snap = self.w_global.tobytes()
                cur_r = self.cur_round
                self._cond.notify_all()
            _send_frame(conn, MSG_HELLO, rank, cur_r, DTYPE_FP32, 1.0, w_snap)

            while not self._stop:
                msg_type, r_rank, rid, dtype, scale, payload = _recv_frame(conn)
                if msg_type == MSG_BYE:
                    with self._cond:
                        self.active_ranks.discard(rank)
                        self.done_ranks.add(rank)
                        if self._round_ranks and self.active_ranks and self.active_ranks.issubset(self._round_ranks):
                            self._finish_round_locked(self.cur_round)
                        self._cond.notify_all()
                    return
                if msg_type != MSG_SYNC:
                    continue
                delta = _decode_delta(payload, dtype, scale)
                catchup_snap = None
                catchup_r = 0
                with self._cond:
                    while rid > self.cur_round and not self._stop:
                        self._cond.wait(timeout=0.5)
                    if rid < self.cur_round:
                        catchup_snap = self.w_global.tobytes()
                        catchup_r = self.cur_round
                    else:
                        if self._round_first_t is None:
                            self._round_first_t = time.perf_counter()
                        if rank not in self._round_ranks:
                            if not self._round_ranks:
                                self._round_sum.fill(0.0)
                            self._round_sum += delta
                            self._round_ranks.add(rank)
                        expected = max(1, len(self.active_ranks))
                        need = self.world_size if not self.done_ranks else expected
                        if len(self._round_ranks) >= need:
                            self._finish_round_locked(rid)
                        else:
                            deadline = time.perf_counter() + self.barrier_timeout_s
                            while rid not in self.round_reply and not self._stop:
                                rem = deadline - time.perf_counter()
                                if rem <= 0:
                                    if rid == self.cur_round and self._round_ranks:
                                        self._finish_round_locked(rid)
                                    break
                                self._cond.wait(timeout=min(rem, 1.0))
                        reply = self.round_reply.get(rid)
                if catchup_snap is not None:
                    _send_frame(conn, MSG_HELLO, rank, catchup_r, DTYPE_FP32, 1.0, catchup_snap)
                elif reply is not None:
                    out_dtype, out_scale, out_bytes = reply
                    _send_frame(conn, MSG_SYNC, rank, rid, out_dtype, out_scale, out_bytes)
        except (ConnectionError, OSError, ValueError):
            with self._cond:
                if rank >= 0:
                    self.active_ranks.discard(rank)
                    if self._round_ranks and self.active_ranks and self.active_ranks.issubset(self._round_ranks):
                        self._finish_round_locked(self.cur_round)
                    self._cond.notify_all()
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def serve_forever(self) -> None:
        self._srv.settimeout(1.0)
        threads: list[threading.Thread] = []
        try:
            while not self._stop:
                try:
                    conn, _ = self._srv.accept()
                except socket.timeout:
                    with self._lock:
                        if len(self.done_ranks) >= self.world_size and not self.active_ranks:
                            break
                    continue
                except OSError:
                    break
                t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
                t.start()
                threads.append(t)
        finally:
            self._stop = True
            try:
                self._srv.close()
            except OSError:
                pass
            for t in threads:
                t.join(timeout=2.0)

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        try:
            self._srv.close()
        except OSError:
            pass

    def stats(self) -> dict:
        with self._lock:
            sha = hashlib.sha256(self.w_global.tobytes()).hexdigest()[:16] if self.w_global is not None else ""
            l2 = float(np.linalg.norm(self.w_global)) if self.w_global is not None else 0.0
            avg_ms = sum(self.round_times_ms) / len(self.round_times_ms) if self.round_times_ms else 0.0
            p50_ms = float(np.median(self.round_times_ms)) if self.round_times_ms else 0.0
            return {
                "rounds_completed": self.rounds_completed,
                "done_ranks": len(self.done_ranks),
                "seen_ranks": len(self.seen_ranks),
                "avg_barrier_ms": round(avg_ms, 2),
                "p50_barrier_ms": round(p50_ms, 2),
                "sha256": sha,
                "l2": round(l2, 6),
            }


class SyncClient:
    """Worker-side persistent TCP client for synchronous or 1-round pipelined Streaming DiLoCo."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        rank: int,
        token: str,
        dtype: str = "fp16s",
        shm_path: str,
        pipelined: bool = True,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.rank = int(rank)
        self.token = token.encode()[:32].ljust(32, b"\x00")
        self.dtype_code = _dtype_code(dtype)
        self.shm_path = Path(shm_path)
        self.pipelined = bool(pipelined)

        self.w_global: Optional[np.ndarray] = None
        self.w_snap: Optional[np.ndarray] = None
        self.next_round = 1
        self.sync_times_ms: list[float] = []
        self.net_times_ms: list[float] = []

        self._sock = self._connect()
        self._bg_exec = ThreadPoolExecutor(max_workers=1) if self.pipelined else None
        self._inflight: Optional[Future] = None
        self._inflight_rid: int = 0

    def _connect(self) -> socket.socket:
        deadline = time.perf_counter() + 180.0
        last_err: Optional[Exception] = None
        while time.perf_counter() < deadline:
            try:
                s = socket.create_connection((self.host, self.port), timeout=30.0)
                _configure_socket(s)
                s.settimeout(360.0)
                s.sendall(MAGIC + self.token)
                return s
            except OSError as exc:
                last_err = exc
                time.sleep(0.5)
        raise RuntimeError(f"SyncClient rank {self.rank} failed to connect to {self.host}:{self.port}: {last_err}")

    def handshake(self, save_fn, load_fn) -> None:
        save_fn(str(self.shm_path))
        init_w = np.fromfile(self.shm_path, dtype=np.float32)
        _send_frame(self._sock, MSG_HELLO, self.rank, 0, DTYPE_FP32, 1.0, init_w.tobytes())
        msg_type, _, cur_r, _, _, payload = _recv_frame(self._sock)
        if msg_type != MSG_HELLO:
            raise RuntimeError(f"unexpected handshake reply {msg_type}")
        self.w_global = np.frombuffer(payload, dtype=np.float32).copy()
        self.w_snap = self.w_global.copy()
        self.next_round = int(cur_r)
        self.w_global.tofile(self.shm_path)
        load_fn(str(self.shm_path))

    def _roundtrip(self, rid: int, delta: np.ndarray) -> tuple[int, int, int, float, bytes, float]:
        t0 = time.perf_counter()
        dtype_c, scale, payload = _encode_delta(delta, self.dtype_code)
        _send_frame(self._sock, MSG_SYNC, self.rank, rid, dtype_c, scale, payload)
        msg_type, _, reply_rid, r_dtype, r_scale, r_payload = _recv_frame(self._sock)
        net_ms = (time.perf_counter() - t0) * 1000.0
        return msg_type, reply_rid, r_dtype, r_scale, r_payload, net_ms

    def _apply_reply(self, reply: tuple[int, int, int, float, bytes, float], expected_rid: int) -> None:
        msg_type, reply_rid, r_dtype, r_scale, r_payload, net_ms = reply
        self.net_times_ms.append(net_ms)
        if msg_type == MSG_HELLO:
            self.w_global = np.frombuffer(r_payload, dtype=np.float32).copy()
            self.next_round = int(reply_rid)
        elif msg_type == MSG_SYNC:
            step = _decode_delta(r_payload, r_dtype, r_scale)
            self.w_global += step
            self.next_round = expected_rid + 1
        else:
            raise RuntimeError(f"unexpected sync reply {msg_type}")

    def sync(self, save_fn, load_fn) -> float:
        t0 = time.perf_counter()
        save_fn(str(self.shm_path))
        w_local = np.fromfile(self.shm_path, dtype=np.float32)

        if not self.pipelined:
            delta = w_local - self.w_global
            rid = self.next_round
            reply = self._roundtrip(rid, delta)
            self._apply_reply(reply, rid)
            self.w_global.tofile(self.shm_path)
            load_fn(str(self.shm_path))
            self.w_snap = self.w_global.copy()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.sync_times_ms.append(dt_ms)
            return dt_ms

        # 1-round pipelined Streaming DiLoCo:
        # delta_new contains ONLY local updates since w_snap (zero double-counting!)
        delta_new = w_local - self.w_snap
        if self._inflight is not None:
            reply = self._inflight.result()
            self._apply_reply(reply, self._inflight_rid)
            self._inflight = None
            w_merged = self.w_global + delta_new
            w_merged.tofile(self.shm_path)
            load_fn(str(self.shm_path))
            self.w_snap = w_merged
        else:
            self.w_snap = w_local.copy()

        rid = self.next_round
        self._inflight_rid = rid
        self._inflight = self._bg_exec.submit(self._roundtrip, rid, delta_new)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.sync_times_ms.append(dt_ms)
        return dt_ms

    def finalize(self, save_fn, load_fn, has_unsynced_updates: bool = False) -> float:
        """Flush any inflight background round (and optional tail updates) so all ranks finish bit-identical."""
        t0 = time.perf_counter()
        if self._inflight is not None:
            reply = self._inflight.result()
            self._apply_reply(reply, self._inflight_rid)
            self._inflight = None
        if has_unsynced_updates:
            save_fn(str(self.shm_path))
            w_local = np.fromfile(self.shm_path, dtype=np.float32)
            delta_tail = w_local - self.w_snap
            rid = self.next_round
            reply = self._roundtrip(rid, delta_tail)
            self._apply_reply(reply, rid)
        self.w_global.tofile(self.shm_path)
        load_fn(str(self.shm_path))
        self.w_snap = self.w_global.copy()
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if self._inflight is not None:
            try:
                self._inflight.result(timeout=30.0)
            except Exception:
                pass
            self._inflight = None
        if self._bg_exec is not None:
            self._bg_exec.shutdown(wait=False)
        try:
            _send_frame(self._sock, MSG_BYE, self.rank, self.next_round, DTYPE_FP32, 1.0, b"")
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        try:
            self.shm_path.unlink(missing_ok=True)
        except OSError:
            pass

    def check_summary(self) -> str:
        if self.w_global is None:
            return ""
        sha = hashlib.sha256(self.w_global.tobytes()).hexdigest()[:16]
        l2 = float(np.linalg.norm(self.w_global))
        avg_stall = sum(self.sync_times_ms) / len(self.sync_times_ms) if self.sync_times_ms else 0.0
        avg_net = sum(self.net_times_ms) / len(self.net_times_ms) if self.net_times_ms else 0.0
        mode = "pipelined" if self.pipelined else "sync"
        return (
            f"[ELASTIC_CHECK] rank={self.rank} mode={mode} rounds={len(self.net_times_ms)} "
            f"avg_stall_ms={avg_stall:.2f} avg_net_ms={avg_net:.2f} sha256={sha} l2={l2:.6f}"
        )


def _selftest() -> None:
    """Verify bit-exact sha256 identity across 4 concurrent workers for sync & pipelined modes."""
    import tempfile

    for mode in ("sync", "pipelined"):
        for dtype in ("fp32", "fp16s", "int8s"):
            pipelined = (mode == "pipelined")
            srv = SyncServer(
                host="127.0.0.1", port=0, world_size=4, token="testtoken1234",
                dtype=dtype, outer_lr=0.7, outer_mom=0.9, hello_barrier=True,
            )
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            rng_init = np.random.default_rng(42).standard_normal(4_100_000).astype(np.float32)

            def run_worker(rank: int) -> tuple[str, float, float]:
                rng = np.random.default_rng(100 + rank)
                w = rng_init.copy() if rank == 0 else np.zeros_like(rng_init)
                with tempfile.TemporaryDirectory() as td:
                    shm = os.path.join(td, f"w{rank}.bin")

                    def save_fn(p: str) -> None:
                        w.tofile(p)

                    def load_fn(p: str) -> None:
                        nonlocal w
                        w = np.fromfile(p, dtype=np.float32)

                    cli = SyncClient(
                        host="127.0.0.1", port=srv.bound_port, rank=rank,
                        token="testtoken1234", dtype=dtype, shm_path=shm, pipelined=pipelined,
                    )
                    cli.handshake(save_fn, load_fn)
                    for step in range(4):
                        w = w + rng.standard_normal(w.size).astype(np.float32) * 1e-3
                        if pipelined:
                            time.sleep(0.08)  # simulate GPU compute overlapping background TCP
                        cli.sync(save_fn, load_fn)
                    # Add partial tail update and verify finalize flushes cleanly
                    w = w + rng.standard_normal(w.size).astype(np.float32) * 1e-3
                    cli.finalize(save_fn, load_fn, has_unsynced_updates=True)
                    sha = hashlib.sha256(w.tobytes()).hexdigest()[:16]
                    avg_stall = sum(cli.sync_times_ms) / len(cli.sync_times_ms)
                    avg_net = sum(cli.net_times_ms) / len(cli.net_times_ms)
                    cli.close()
                    return sha, avg_stall, avg_net

            with ThreadPoolExecutor(max_workers=4) as ex:
                outs = list(ex.map(run_worker, range(4)))
            t_srv.join(timeout=5.0)
            shas = {s for s, _, _ in outs}
            st = srv.stats()
            assert len(shas) == 1 and next(iter(shas)) == st["sha256"], f"SHA mismatch {shas} vs {st}"
            assert st["rounds_completed"] == 5, f"expected 5 rounds, got {st}"
            print(
                f"SELFTEST {mode:9s} {dtype:5s} PASS: 4 workers bit-exact sha256={st['sha256']} "
                f"stall={outs[0][1]:.1f}ms net={outs[0][2]:.1f}ms barrier={st['avg_barrier_ms']:.1f}ms"
            )


if __name__ == "__main__":
    _selftest()
