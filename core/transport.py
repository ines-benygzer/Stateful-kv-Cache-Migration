"""Two-Process TCP Handover Runtime for ContinuumKV.

Provides a real multi-process Edge <-> Cloud transport layer over TCP sockets:
- `CloudWorkerServer`: Runs an `InferenceWorker` in a dedicated process, handling
  `ping`, `resume_state` (stateful KV-cache import + decode), `cold_reprefill`
  (cold prompt recomputation + decode), and `shutdown`.
- `EdgeHandoverClient`: Sends length-prefixed binary frames over TCP (raw loopback
  or token-bucket paced to a `NetworkProfile`), measuring actual end-to-end
  wall-clock TTFRT, wire latency, and server-side breakdown.

Can be launched directly as a server process:
    python -m core.transport --host 127.0.0.1 --port 0 --device cpu
"""

import argparse
import json
import os
import random
import socket
import struct
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.network_sim import NetworkProfile
from core.worker import InferenceWorker

_LEN_STRUCT = struct.Struct(">I")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed prematurely while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket) -> Tuple[Dict[str, Any], bytes]:
    header_len = _LEN_STRUCT.unpack(_recv_exact(sock, 4))[0]
    header = json.loads(_recv_exact(sock, header_len).decode("utf-8"))
    payload_len = _LEN_STRUCT.unpack(_recv_exact(sock, 4))[0]
    payload = _recv_exact(sock, payload_len) if payload_len > 0 else b""
    return header, payload


def _send_frame(
    sock: socket.socket,
    header: Dict[str, Any],
    payload: bytes = b"",
    bandwidth_mbps: Optional[float] = None,
    chunk_size: int = 16384,
) -> None:
    header_bytes = json.dumps(header).encode("utf-8")
    prefix = _LEN_STRUCT.pack(len(header_bytes)) + header_bytes + _LEN_STRUCT.pack(len(payload))

    if bandwidth_mbps is None or bandwidth_mbps <= 0 or len(payload) == 0:
        sock.sendall(prefix + payload)
        return

    bytes_per_sec = (bandwidth_mbps * 1_000_000.0) / 8.0
    sock.sendall(prefix)
    t_start = time.perf_counter()
    sent = 0
    view = memoryview(payload)
    while sent < len(payload):
        end = min(len(payload), sent + chunk_size)
        sock.sendall(view[sent:end])
        sent = end
        target_elapsed = sent / bytes_per_sec
        actual_elapsed = time.perf_counter() - t_start
        if target_elapsed > actual_elapsed:
            time.sleep(target_elapsed - actual_elapsed)


class CloudWorkerServer:
    """TCP server wrapping an `InferenceWorker` for stateful resume and cold re-prefill."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        worker_id: str = "CloudNode-TCP",
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: Optional[str] = None,
        torch_dtype: torch.dtype = torch.float32,
    ):
        self.host = host
        self.requested_port = port
        self.worker = InferenceWorker(
            worker_id=worker_id,
            model_name=model_name,
            device=device,
            torch_dtype=torch_dtype,
        )
        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self.bound_port: Optional[int] = None

    def start(self, preload_model: bool = True) -> int:
        if preload_model:
            self.worker.load_model()

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.requested_port))
        self._sock.listen(8)
        self._sock.settimeout(0.5)
        self.bound_port = self._sock.getsockname()[1]
        return self.bound_port

    def serve_forever(self) -> None:
        if self._sock is None:
            raise RuntimeError("Server socket not bound; call start() first.")
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._handle_connection(conn)

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def _handle_connection(self, conn: socket.socket) -> None:
        while not self._stop_event.is_set():
            try:
                header, payload = _recv_frame(conn)
            except ConnectionError:
                break

            op = header.get("op")
            if op == "ping":
                _send_frame(conn, {
                    "status": "ok",
                    "worker_id": self.worker.worker_id,
                    "device": self.worker.device,
                    "model_name": self.worker.model_name,
                })

            elif op == "resume_state":
                t_srv_start = time.perf_counter()
                max_new = int(header.get("max_new_tokens", 1))
                c_tokens, c_kv, c_pending, _, import_ms = self.worker.import_state(payload)
                res = self.worker.generate(
                    cached_token_ids=c_tokens,
                    past_key_values=c_kv,
                    pending_token_id=c_pending,
                    max_new_tokens=max_new,
                )
                steps = res["step_latencies_ms"]
                first_tok_ms = steps[0] if steps else 0.0
                rem_decode_ms = sum(steps[1:]) if len(steps) > 1 else 0.0
                server_total_ms = (time.perf_counter() - t_srv_start) * 1000.0
                server_ttfrt_ms = import_ms + first_tok_ms
                _send_frame(conn, {
                    "status": "ok",
                    "op": "resume_state",
                    "import_ms": import_ms,
                    "prefill_ms": 0.0,
                    "first_token_ms": first_tok_ms,
                    "remaining_decode_ms": rem_decode_ms,
                    "server_ttfrt_ms": server_ttfrt_ms,
                    "server_total_ms": server_total_ms,
                    "generated_token_ids": res["generated_token_ids"],
                    "full_text": res["full_text"],
                })

            elif op == "cold_reprefill":
                t_srv_start = time.perf_counter()
                max_new = int(header.get("max_new_tokens", 1))
                token_list: List[int] = header["prompt_token_ids"]
                prompt_ids = torch.tensor([token_list], dtype=torch.long)
                res = self.worker.generate(
                    prompt_token_ids=prompt_ids,
                    max_new_tokens=max_new,
                )
                steps = res["step_latencies_ms"]
                first_tok_ms = steps[0] if steps else 0.0
                rem_decode_ms = sum(steps[1:]) if len(steps) > 1 else 0.0
                server_total_ms = (time.perf_counter() - t_srv_start) * 1000.0
                server_ttfrt_ms = float(res["prefill_time_ms"]) + first_tok_ms
                _send_frame(conn, {
                    "status": "ok",
                    "op": "cold_reprefill",
                    "import_ms": 0.0,
                    "prefill_ms": res["prefill_time_ms"],
                    "first_token_ms": first_tok_ms,
                    "remaining_decode_ms": rem_decode_ms,
                    "server_ttfrt_ms": server_ttfrt_ms,
                    "server_total_ms": server_total_ms,
                    "generated_token_ids": res["generated_token_ids"],
                    "full_text": res["full_text"],
                })

            elif op == "shutdown":
                _send_frame(conn, {"status": "ok", "op": "shutdown"})
                self.stop()
                break

            else:
                _send_frame(conn, {"status": "error", "error": f"Unknown op: {op}"})


class EdgeHandoverClient:
    """TCP client executing real stateful or cold-reprefill handovers to `CloudWorkerServer`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host = host
        self.port = port

    def _rpc(
        self,
        header: Dict[str, Any],
        payload: bytes = b"",
        network_profile: Optional[NetworkProfile] = None,
        with_jitter: bool = False,
    ) -> Tuple[Dict[str, Any], float]:
        rtt_ms = 0.0
        bw_mbps = None
        if network_profile is not None:
            jitter = random.gauss(0.0, network_profile.jitter_ms) if with_jitter and network_profile.jitter_ms > 0 else 0.0
            rtt_ms = max(0.1, network_profile.rtt_ms + jitter)
            bw_mbps = network_profile.bandwidth_mbps

        with socket.create_connection((self.host, self.port), timeout=120.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t0 = time.perf_counter()
            if rtt_ms > 0:
                time.sleep(rtt_ms / 1000.0)
            _send_frame(sock, header, payload, bandwidth_mbps=bw_mbps)
            resp_header, _ = _recv_frame(sock)
            total_rpc_ms = (time.perf_counter() - t0) * 1000.0

        if resp_header.get("status") != "ok":
            raise RuntimeError(f"CloudWorkerServer error: {resp_header}")
        return resp_header, total_rpc_ms

    def ping(self) -> Dict[str, Any]:
        resp, _ = self._rpc({"op": "ping"})
        return resp

    def shutdown(self) -> None:
        try:
            self._rpc({"op": "shutdown"})
        except OSError:
            pass

    def handover_stateful(
        self,
        payload: bytes,
        export_ms: float,
        max_new_tokens: int = 1,
        network_profile: Optional[NetworkProfile] = None,
        with_jitter: bool = False,
    ) -> Dict[str, Any]:
        """Transfers serialized KV state over TCP and measures end-to-end TTFRT."""
        resp, rpc_ms = self._rpc(
            {"op": "resume_state", "max_new_tokens": max_new_tokens},
            payload=payload,
            network_profile=network_profile,
            with_jitter=with_jitter,
        )
        wire_ms = max(0.0, rpc_ms - float(resp["server_total_ms"]))
        measured_ttfrt_ms = export_ms + wire_ms + float(resp["server_ttfrt_ms"])
        resp["payload_bytes"] = len(payload)
        resp["export_ms"] = export_ms
        resp["wire_ms"] = wire_ms
        resp["rpc_ms"] = rpc_ms
        resp["measured_ttfrt_ms"] = measured_ttfrt_ms
        return resp

    def handover_cold_reprefill(
        self,
        cached_token_ids: torch.Tensor,
        max_new_tokens: int = 1,
        network_profile: Optional[NetworkProfile] = None,
        with_jitter: bool = False,
    ) -> Dict[str, Any]:
        """Sends token IDs over TCP and runs real cold prefill + decode on CloudWorkerServer."""
        token_list = cached_token_ids[0].detach().to("cpu").tolist()
        header = {"op": "cold_reprefill", "prompt_token_ids": token_list, "max_new_tokens": max_new_tokens}
        resp, rpc_ms = self._rpc(
            header,
            payload=b"",
            network_profile=network_profile,
            with_jitter=with_jitter,
        )
        wire_ms = max(0.0, rpc_ms - float(resp["server_total_ms"]))
        measured_ttfrt_ms = wire_ms + float(resp["server_ttfrt_ms"])
        resp["payload_bytes"] = len(json.dumps(token_list).encode("utf-8"))
        resp["export_ms"] = 0.0
        resp["wire_ms"] = wire_ms
        resp["rpc_ms"] = rpc_ms
        resp["measured_ttfrt_ms"] = measured_ttfrt_ms
        return resp


def main() -> None:
    parser = argparse.ArgumentParser(description="ContinuumKV Cloud Worker TCP Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--worker-id", type=str, default="CloudNode-TCP")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--ready-file", type=str, default=None, help="Optional file to write bound port")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    server = CloudWorkerServer(
        host=args.host,
        port=args.port,
        worker_id=args.worker_id,
        model_name=args.model,
        device=args.device,
        torch_dtype=dtype_map[args.dtype],
    )
    bound_port = server.start(preload_model=True)
    if args.ready_file:
        with open(args.ready_file, "w") as f:
            f.write(str(bound_port))
    print(f"[CloudWorkerServer] Listening on {args.host}:{bound_port} (device={server.worker.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()


if __name__ == "__main__":
    main()
