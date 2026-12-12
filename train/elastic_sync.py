"""Elastic multi-container weight synchronization (DiLoCo / Streaming DiLoCo / Local-SGD).

Bypasses single-container CPU limits (e.g. Modal's 64-core cap) by allowing N independent
GPU containers (each with 24-32 dedicated physical CPU cores) to train one unified Bopl RL
policy over persistent TCP connections (e.g. Modal `modal.forward(port, unencrypted=True)`).

Production features:
  - sync / pipelined (1-round overlapped Streaming DiLoCo) modes, both bit-exact sha256 across ranks
  - Elastic preemption survival: once all initial workers connect, dropping a preempted worker
    releases barriers immediately (zero stall) and Modal-retried workers rejoin via MSG_HELLO with
    the exact latest w_global + cur_round.
  - Global target_rounds + MSG_DONE: every active & rejoined worker exits cleanly at the exact
    same global round with identical weights.
  - Periodic atomic coordinator checkpointing (live + FP64 EMA + sidecar JSON + resumable
    coord_state.npz with outer Nesterov momentum buffer) + optional on_checkpoint callback.

Wire protocol (little-endian):
  Auth handshake: 4B magic b"BPLC" + 32B shared token
  Frame header:   4B magic b"BPLC" + 4B msg_type + 4B rank + 4B round_id + 4B dtype + 4B scale_f32 + 8B n_bytes (32 bytes total)
  Messages:
    MSG_HELLO (1): worker -> server (rank, initial fp32 weights);
                   server -> worker (exact current w_global fp32 + cur_round)
    MSG_SYNC  (2): worker -> server (round_id, delta in fp32 / dynamic-scaled fp16s / block-scaled int8s);
                   server -> worker (round_id, quantized outer_step applied identically -> bit-exact sha256)
    MSG_BYE   (3): worker -> server (clean exit)
    MSG_DONE  (4): server -> worker (target_rounds reached; payload = exact final w_global fp32)
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

MAGIC = b"BPLC"
HDR_FMT = "<4sIIIIfQ"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 32 bytes

MSG_HELLO = 1
MSG_SYNC = 2
MSG_BYE = 3
MSG_DONE = 4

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


def _write_atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def _write_sidecar(bin_path: Path, template: dict, *, learner_steps: int, weights_kind: str) -> None:
    meta = json.loads(json.dumps(template))
    digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    meta["learner_steps"] = int(learner_steps)
    meta["game_steps"] = int(round(learner_steps * 4 / 3))
    meta["weights_sha256"] = digest
    meta["sha256"] = digest
    meta["weights_bytes"] = bin_path.stat().st_size
    if isinstance(meta.get("config"), dict):
        meta["config"]["weights"] = weights_kind
    sidecar = Path(str(bin_path) + ".json")
    _write_atomic_bytes(sidecar, (json.dumps(meta, indent=2) + "\n").encode())


class SyncServer:
    """Multi-container barrier & DiLoCo/FedAvg aggregator with preemption-proof rejoin & checkpointing."""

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
        barrier_timeout_s: float = 90.0,
        hello_barrier: bool = True,
        hello_timeout_s: float = 300.0,
        target_rounds: int = 0,
        steps_per_worker_round: int = 0,
        checkpoint_dir: Optional[str | Path] = None,
        checkpoint_every_rounds: int = 0,
        sidecar_template: Optional[dict] = None,
        init_weights_path: Optional[str | Path] = None,
        resume_state_path: Optional[str | Path] = None,
        on_checkpoint: Optional[Callable[[dict], None]] = None,
    ) -> None:
        self.host = host.strip("[]")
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
        self.target_rounds = int(target_rounds)
        self.steps_per_worker_round = int(steps_per_worker_round)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.checkpoint_every_rounds = int(checkpoint_every_rounds)
        self.sidecar_template = sidecar_template
        cfg = (sidecar_template or {}).get("config") or {}
        self.learner_delay = cfg.get("learner_delay_ticks", cfg.get("observation_delay_ticks", 9))
        self.on_checkpoint = on_checkpoint

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self._done_all = False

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
        self._started_all = self.world_size <= 1

        self.cur_round = 1
        self.round_reply: dict[int, tuple[int, int, float, bytes]] = {}
        self.rounds_completed = 0
        self.global_steps = 0
        self.round_times_ms: list[float] = []
        self._round_first_t: Optional[float] = None
        self._ckpt_exec = ThreadPoolExecutor(max_workers=1) if self.checkpoint_dir else None
        self._ckpt_futs: list[Future] = []
        self.saved_checkpoints: list[dict] = []
        self._start_t = time.perf_counter()

        # Optional pre-load from resume_state_path or init_weights_path
        if resume_state_path and Path(resume_state_path).is_file():
            with np.load(str(resume_state_path), allow_pickle=False) as z:
                # Legacy elastic runs always used nine ticks. Never silently relabel a resumed run.
                saved_delay = int(z.get("learner_delay_ticks", 9))
                if sidecar_template is None:
                    self.learner_delay = saved_delay
                elif saved_delay != self.learner_delay:
                    raise ValueError(f"Resuming delay {saved_delay} with {self.learner_delay}; use a new run tag")
                self.w_global = z["w_global"].astype(np.float32).copy()
                self.w_ema = z["w_ema"].astype(np.float64).copy()
                if "outer_buf" in z and z["outer_buf"].size == self.w_global.size:
                    self.outer_buf = z["outer_buf"].astype(np.float32).copy()
                self._round_sum = np.zeros_like(self.w_global, dtype=np.float32)
                self.rounds_completed = int(z["rounds_completed"])
                self.cur_round = self.rounds_completed + 1
                self.global_steps = int(z["global_steps"])
            if self.target_rounds > 0 and self.rounds_completed >= self.target_rounds:
                self._done_all = True
        elif init_weights_path and Path(init_weights_path).is_file():
            w0 = np.fromfile(str(init_weights_path), dtype=np.float32).copy()
            self.w_global = w0
            self.w_ema = w0.astype(np.float64)
            self._round_sum = np.zeros_like(w0, dtype=np.float32)

        if ":" in self.host:
            self._srv = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
            self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                self._srv.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
        else:
            self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(max(64, world_size * 4))
        self.bound_port = self._srv.getsockname()[1]

    def _save_checkpoint_bg(
        self,
        w_live: np.ndarray,
        w_ema: np.ndarray,
        outer_buf: Optional[np.ndarray],
        rounds_done: int,
        g_steps: int,
        tag: str,
    ) -> None:
        if self.checkpoint_dir is None:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        live_p = self.checkpoint_dir / f"policy-{tag}.bin"
        ema_p = self.checkpoint_dir / f"policy-{tag}-ema.bin"
        _write_atomic_bytes(live_p, w_live.astype(np.float32).tobytes())
        _write_atomic_bytes(ema_p, w_ema.astype(np.float32).tobytes())
        if self.sidecar_template is not None:
            _write_sidecar(live_p, self.sidecar_template, learner_steps=g_steps, weights_kind="live")
            _write_sidecar(ema_p, self.sidecar_template, learner_steps=g_steps, weights_kind="ema")
        state_tmp = self.checkpoint_dir / f".coord_state.tmp.{os.getpid()}.npz"
        state_dst = self.checkpoint_dir / "coord_state.npz"
        np.savez(
            str(state_tmp),
            w_global=w_live.astype(np.float32),
            w_ema=w_ema.astype(np.float64),
            outer_buf=(outer_buf.astype(np.float32) if outer_buf is not None else np.empty(0, dtype=np.float32)),
            learner_delay_ticks=np.int64(self.learner_delay),
            rounds_completed=np.int64(rounds_done),
            global_steps=np.int64(g_steps),
        )
        state_tmp.replace(state_dst)
        rec = {
            "tag": tag,
            "rounds_completed": rounds_done,
            "global_steps": g_steps,
            "live_path": str(live_p),
            "ema_path": str(ema_p),
            "state_path": str(state_dst),
            "sha256": hashlib.sha256(w_live.astype(np.float32).tobytes()).hexdigest()[:16],
            "elapsed_s": round(time.perf_counter() - self._start_t, 1),
        }
        with self._lock:
            self.saved_checkpoints.append(rec)
        if self.on_checkpoint is not None:
            try:
                self.on_checkpoint(rec)
            except Exception as exc:
                print(f"[SyncServer] on_checkpoint error: {exc}", flush=True)

    def _maybe_schedule_checkpoint_locked(self, force_tag: Optional[str] = None) -> None:
        if self.checkpoint_dir is None or self._ckpt_exec is None or self.w_global is None:
            return
        if force_tag is None:
            if self.checkpoint_every_rounds <= 0 or (self.rounds_completed % self.checkpoint_every_rounds) != 0:
                return
            tag = f"r{self.rounds_completed:05d}-{self.global_steps:012d}"
        else:
            tag = force_tag
        w_live = self.w_global.copy()
        w_ema = self.w_ema.copy() if self.w_ema is not None else self.w_global.astype(np.float64)
        ob = self.outer_buf.copy() if self.outer_buf is not None else None
        fut = self._ckpt_exec.submit(self._save_checkpoint_bg, w_live, w_ema, ob, self.rounds_completed, self.global_steps, tag)
        self._ckpt_futs.append(fut)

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

        self.rounds_completed += 1
        self.global_steps += n_arrived * self.steps_per_worker_round
        self._round_ranks.clear()
        self.cur_round = rid + 1

        reached_target = self.target_rounds > 0 and self.rounds_completed >= self.target_rounds
        if reached_target:
            self._done_all = True
            self.round_reply[rid] = (MSG_DONE, DTYPE_FP32, 1.0, self.w_global.tobytes())
        else:
            self.round_reply[rid] = (MSG_SYNC, out_dtype, out_scale, out_bytes)

        for old in list(self.round_reply.keys()):
            if old < rid - 4:
                del self.round_reply[old]
        if self._round_first_t is not None:
            r_ms = (time.perf_counter() - self._round_first_t) * 1000.0
            self.round_times_ms.append(r_ms)
            self._round_first_t = None
        else:
            r_ms = 0.0

        if self.rounds_completed in (1, 5) or (self.rounds_completed % 20 == 0):
            dt = max(time.perf_counter() - self._start_t, 1e-3)
            sps_m = (self.global_steps / dt) / 1e6 if self.global_steps > 0 else 0.0
            tgt = f"/{self.target_rounds}" if self.target_rounds > 0 else ""
            print(
                f"[SyncServer] round={self.rounds_completed}{tgt} active={len(self.active_ranks)}/{self.world_size} "
                f"steps={self.global_steps/1e9:.2f}B avg_sps={sps_m:.2f}M barrier={r_ms:.0f}ms",
                flush=True,
            )

        if reached_target:
            self._maybe_schedule_checkpoint_locked(force_tag="final")
        else:
            self._maybe_schedule_checkpoint_locked()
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
                if self._done_all:
                    w_snap = self.w_global.tobytes()
                    cur_r = self.cur_round
                    self.done_ranks.add(rank)
                    _done_now = True
                else:
                    _done_now = False
                    self.active_ranks.add(rank)
                    self.seen_ranks.add(rank)
                    if len(self.seen_ranks) >= self.world_size:
                        self._started_all = True
                    if self._hello_first_t is None:
                        self._hello_first_t = time.perf_counter()
                    if not self._hello_released and len(self.seen_ranks) >= self.world_size:
                        self._hello_released = True
                        self._start_t = time.perf_counter()
                        self._cond.notify_all()
                    elif not self._hello_released:
                        deadline = self._hello_first_t + self.hello_timeout_s
                        while not self._hello_released and not self._stop:
                            rem = deadline - time.perf_counter()
                            if rem <= 0:
                                self._hello_released = True
                                self._started_all = True
                                self._cond.notify_all()
                                break
                            self._cond.wait(timeout=min(rem, 1.0))
                    w_snap = self.w_global.tobytes()
                    cur_r = self.cur_round
                    self._cond.notify_all()
            if _done_now:
                _send_frame(conn, MSG_DONE, rank, cur_r, DTYPE_FP32, 1.0, w_snap)
                return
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
                catchup_msg = None
                reply = None
                with self._cond:
                    if self._done_all:
                        catchup_msg = (MSG_DONE, self.cur_round, self.w_global.tobytes())
                    else:
                        while rid > self.cur_round and not self._stop and not self._done_all:
                            self._cond.wait(timeout=0.5)
                        if self._done_all:
                            catchup_msg = (MSG_DONE, self.cur_round, self.w_global.tobytes())
                        elif rid < self.cur_round:
                            catchup_msg = (MSG_HELLO, self.cur_round, self.w_global.tobytes())
                        else:
                            if self._round_first_t is None:
                                self._round_first_t = time.perf_counter()
                            if rank not in self._round_ranks:
                                if not self._round_ranks:
                                    self._round_sum.fill(0.0)
                                self._round_sum += delta
                                self._round_ranks.add(rank)
                            expected = max(1, len(self.active_ranks))
                            # Once initial hello barrier passed, never stall on preempted/missing ranks!
                            need = expected if (self._started_all or self.done_ranks) else self.world_size
                            if len(self._round_ranks) >= need:
                                self._finish_round_locked(rid)
                            else:
                                deadline = time.perf_counter() + self.barrier_timeout_s
                                while rid not in self.round_reply and not self._stop and not self._done_all:
                                    rem = deadline - time.perf_counter()
                                    if rem <= 0:
                                        if rid == self.cur_round and self._round_ranks:
                                            self._finish_round_locked(rid)
                                        break
                                    self._cond.wait(timeout=min(rem, 1.0))
                            reply = self.round_reply.get(rid)
                            if reply is None and self._done_all:
                                catchup_msg = (MSG_DONE, self.cur_round, self.w_global.tobytes())
                if catchup_msg is not None:
                    c_type, c_r, c_bytes = catchup_msg
                    _send_frame(conn, c_type, rank, c_r, DTYPE_FP32, 1.0, c_bytes)
                    if c_type == MSG_DONE:
                        with self._cond:
                            self.active_ranks.discard(rank)
                            self.done_ranks.add(rank)
                            self._cond.notify_all()
                        return
                elif reply is not None:
                    r_type, out_dtype, out_scale, out_bytes = reply
                    _send_frame(conn, r_type, rank, rid, out_dtype, out_scale, out_bytes)
                    if r_type == MSG_DONE:
                        with self._cond:
                            self.active_ranks.discard(rank)
                            self.done_ranks.add(rank)
                            self._cond.notify_all()
                        return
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
        done_since: Optional[float] = None
        listen_started = time.perf_counter()
        try:
            while not self._stop:
                try:
                    conn, _ = self._srv.accept()
                except socket.timeout:
                    with self._lock:
                        if self._done_all:
                            if not self.active_ranks:
                                break
                            if done_since is None:
                                done_since = time.perf_counter()
                            elif time.perf_counter() - done_since > 30.0:
                                break
                        elif len(self.done_ranks) >= self.world_size and not self.active_ranks:
                            break
                        elif not self.seen_ranks and (time.perf_counter() - listen_started) > max(420.0, self.hello_timeout_s + 120.0):
                            print("[SyncServer] Aborting: no workers connected before startup timeout.", flush=True)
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
                t.join(timeout=5.0)
            # Flush already-scheduled checkpoints first so we never double-save "final"
            for fut in list(self._ckpt_futs):
                try:
                    fut.result(timeout=120.0)
                except Exception as exc:
                    print(f"[SyncServer] checkpoint flush error: {exc}", flush=True)
            self._ckpt_futs.clear()
            if self.checkpoint_dir is not None and self.w_global is not None:
                if not any(c["tag"] == "final" for c in self.saved_checkpoints):
                    with self._lock:
                        self._maybe_schedule_checkpoint_locked(force_tag="final")
            for fut in self._ckpt_futs:
                try:
                    fut.result(timeout=120.0)
                except Exception as exc:
                    print(f"[SyncServer] checkpoint flush error: {exc}", flush=True)
            if self._ckpt_exec is not None:
                self._ckpt_exec.shutdown(wait=True)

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
                "global_steps": self.global_steps,
                "done_ranks": len(self.done_ranks),
                "seen_ranks": len(self.seen_ranks),
                "avg_barrier_ms": round(avg_ms, 2),
                "p50_barrier_ms": round(p50_ms, 2),
                "sha256": sha,
                "l2": round(l2, 6),
                "checkpoints": list(self.saved_checkpoints),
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
        self.host = host.strip("[]")
        self.port = int(port)
        self.rank = int(rank)
        self.token = token.encode()[:32].ljust(32, b"\x00")
        self.dtype_code = _dtype_code(dtype)
        self.shm_path = Path(shm_path)
        self.pipelined = bool(pipelined)

        self.w_global: Optional[np.ndarray] = None
        self.w_snap: Optional[np.ndarray] = None
        self.next_round = 1
        self.done = False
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

    def handshake(self, save_fn, load_fn) -> bool:
        """Returns False if server already reached target_rounds (MSG_DONE)."""
        save_fn(str(self.shm_path))
        init_w = np.fromfile(self.shm_path, dtype=np.float32)
        _send_frame(self._sock, MSG_HELLO, self.rank, 0, DTYPE_FP32, 1.0, init_w.tobytes())
        msg_type, _, cur_r, _, _, payload = _recv_frame(self._sock)
        if msg_type not in (MSG_HELLO, MSG_DONE):
            raise RuntimeError(f"unexpected handshake reply {msg_type}")
        self.w_global = np.frombuffer(payload, dtype=np.float32).copy()
        self.w_snap = self.w_global.copy()
        self.next_round = int(cur_r)
        self.w_global.tofile(self.shm_path)
        load_fn(str(self.shm_path))
        if msg_type == MSG_DONE:
            self.done = True
            return False
        return True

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
        if msg_type == MSG_DONE:
            self.w_global = np.frombuffer(r_payload, dtype=np.float32).copy()
            self.next_round = int(reply_rid)
            self.done = True
        elif msg_type == MSG_HELLO:
            self.w_global = np.frombuffer(r_payload, dtype=np.float32).copy()
            self.next_round = int(reply_rid)
        elif msg_type == MSG_SYNC:
            step = _decode_delta(r_payload, r_dtype, r_scale)
            self.w_global += step
            self.next_round = expected_rid + 1
        else:
            raise RuntimeError(f"unexpected sync reply {msg_type}")

    def sync(self, save_fn, load_fn) -> float:
        if self.done:
            return 0.0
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

        delta_new = w_local - self.w_snap
        if self._inflight is not None:
            reply = self._inflight.result()
            self._apply_reply(reply, self._inflight_rid)
            self._inflight = None
            if self.done:
                self.w_global.tofile(self.shm_path)
                load_fn(str(self.shm_path))
                self.w_snap = self.w_global.copy()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.sync_times_ms.append(dt_ms)
                return dt_ms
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
        if has_unsynced_updates and not self.done:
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
        if not self.done:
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
            f"done={int(self.done)} avg_stall_ms={avg_stall:.2f} avg_net_ms={avg_net:.2f} sha256={sha} l2={l2:.6f}"
        )


def _selftest() -> None:
    """Verify bit-exact sha256 across sync/pipelined, preemption+rejoin, target_rounds, and checkpoint resume."""
    import tempfile

    # 1. Basic 4-worker parity across modes and dtypes
    for mode in ("sync", "pipelined"):
        for dtype in ("fp32", "fp16s", "int8s"):
            pipelined = (mode == "pipelined")
            srv = SyncServer(
                host="127.0.0.1", port=0, world_size=4, token="testtoken1234",
                dtype=dtype, outer_lr=0.7, outer_mom=0.9, hello_barrier=True,
            )
            t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
            t_srv.start()
            rng_init = np.random.default_rng(42).standard_normal(500_000).astype(np.float32)

            def run_worker(rank: int) -> tuple[str, float, float]:
                rng = np.random.default_rng(100 + rank)
                w = rng_init.copy() if rank == 0 else np.zeros_like(rng_init)
                with tempfile.TemporaryDirectory() as td:
                    shm = os.path.join(td, f"w{rank}.bin")
                    def save_fn(p: str) -> None: w.tofile(p)
                    def load_fn(p: str) -> None:
                        nonlocal w
                        w = np.fromfile(p, dtype=np.float32)
                    cli = SyncClient(
                        host="127.0.0.1", port=srv.bound_port, rank=rank,
                        token="testtoken1234", dtype=dtype, shm_path=shm, pipelined=pipelined,
                    )
                    cli.handshake(save_fn, load_fn)
                    for _ in range(4):
                        w = w + rng.standard_normal(w.size).astype(np.float32) * 1e-3
                        cli.sync(save_fn, load_fn)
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
            print(f"SELFTEST {mode:9s} {dtype:5s} PASS: sha256={st['sha256']} rounds={st['rounds_completed']}")

    # 2. Preemption + Rejoin + target_rounds + Coordinator checkpoint save/resume
    with tempfile.TemporaryDirectory() as ckpt_td:
        ckpt_dir = Path(ckpt_td) / "ckpts"
        rng_init = np.random.default_rng(99).standard_normal(250_000).astype(np.float32)
        srv = SyncServer(
            host="127.0.0.1", port=0, world_size=4, token="preempttok",
            dtype="fp16s", outer_lr=0.7, outer_mom=0.85, hello_barrier=True,
            target_rounds=6, steps_per_worker_round=1_000_000,
            checkpoint_dir=ckpt_dir, checkpoint_every_rounds=3,
            sidecar_template={"schema": 1, "config": {"weights": "live", "learner_delay_ticks": 0}},
        )
        t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
        t_srv.start()

        def run_with_preempt(rank: int) -> str:
            rng = np.random.default_rng(200 + rank)
            w = rng_init.copy()
            with tempfile.TemporaryDirectory() as td:
                shm = os.path.join(td, f"w{rank}.bin")
                def save_fn(p: str) -> None: w.tofile(p)
                def load_fn(p: str) -> None:
                    nonlocal w
                    w = np.fromfile(p, dtype=np.float32)
                cli = SyncClient(
                    host="127.0.0.1", port=srv.bound_port, rank=rank,
                    token="preempttok", dtype="fp16s", shm_path=shm, pipelined=True,
                )
                cli.handshake(save_fn, load_fn)
                for step in range(20):
                    if cli.done:
                        break
                    # Simulate rank 2 getting abruptly preempted after round 2, then rejoining!
                    if rank == 2 and step == 2:
                        cli._sock.close()
                        time.sleep(0.15)
                        cli = SyncClient(
                            host="127.0.0.1", port=srv.bound_port, rank=rank,
                            token="preempttok", dtype="fp16s", shm_path=shm, pipelined=True,
                        )
                        if not cli.handshake(save_fn, load_fn):
                            break
                    w = w + rng.standard_normal(w.size).astype(np.float32) * 1e-3
                    time.sleep(0.02)
                    cli.sync(save_fn, load_fn)
                cli.finalize(save_fn, load_fn, has_unsynced_updates=False)
                sha = hashlib.sha256(w.tobytes()).hexdigest()[:16]
                cli.close()
                return sha

        with ThreadPoolExecutor(max_workers=4) as ex:
            shas = set(ex.map(run_with_preempt, range(4)))
        t_srv.join(timeout=10.0)
        st = srv.stats()
        assert len(shas) == 1 and next(iter(shas)) == st["sha256"], f"Preempt SHA mismatch {shas} vs {st}"
        assert st["rounds_completed"] == 6, f"expected 6 rounds, got {st}"
        assert (ckpt_dir / "policy-final-ema.bin").is_file() and (ckpt_dir / "coord_state.npz").is_file()
        # Verify resume restores exact weights & round count
        srv2 = SyncServer(
            host="127.0.0.1", port=0, world_size=4, token="preempttok",
            resume_state_path=ckpt_dir / "coord_state.npz", target_rounds=10,
        )
        assert srv2.rounds_completed == 6 and srv2.stats()["sha256"] == st["sha256"]
        assert srv2.learner_delay == 0
        srv2.stop()
        try:
            SyncServer(host="127.0.0.1", port=0, world_size=4, token="preempttok",
                       resume_state_path=ckpt_dir / "coord_state.npz",
                       sidecar_template={"config": {"learner_delay_ticks": 9}})
        except ValueError as exc:
            assert "Resuming delay 0 with 9" in str(exc)
        else:
            raise AssertionError("Coordinator resumed with the wrong observation delay")
        print(f"SELFTEST preemption+rejoin+ckpt+resume PASS: sha256={st['sha256']} rounds={st['rounds_completed']} ckpts={len(st['checkpoints'])}")


if __name__ == "__main__":
    _selftest()
