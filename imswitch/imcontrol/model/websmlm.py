"""Frames of a running STORM acquisition for webSMLM (https://github.com/HohlbeinLab/webSMLM).

webSMLM connects to a WebSocket and takes ImageJ-TIFF chunks, one per binary message; it
answers each with ``{"cmd": "ack", "framesReceived", "chunkCount", "ok"}`` and ends its session
on ``{"cmd": "stop"}``. It looks over the acquisition's shoulder: when the browser or the
network is slower than the camera, chunks are left out and counted, nothing waits for it.
"""
import asyncio
import collections
import io
import json
import threading
from typing import Any, Deque, Dict, List, Optional, Sequence

import numpy as np
import tifffile


class WebSMLMBridge:
    CHUNK = 32              # frames per message
    MAX_IN_FLIGHT = 3       # chunks sent and not yet answered
    MAX_READY = 64 * 2 ** 20        # bytes of chunks waiting to be sent

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: List[np.ndarray] = []
        self._ready: Deque[List[np.ndarray]] = collections.deque()
        self._connection = 0
        self.running = False        # an acquisition delivers frames: start() ... end()
        self.connected = False
        self.frames_sent = self.frames_acked = self.frames_skipped = 0
        self._chunks_sent = self._chunks_acked = 0

    def start(self) -> None:
        """A new acquisition. A page still busy with the last one is let go: it connects again
        and begins a new session."""
        with self._lock:
            self._connection += 1
            self._pending = []
            self._ready.clear()
            self.frames_sent = self.frames_acked = self.frames_skipped = 0
            self.connected = False
            self.running = True

    def end(self) -> None:
        """No more frames; the page gets the waiting ones, then the stop."""
        self.running = False

    def on_frames(self, frames: Sequence[np.ndarray], first_index: int = 0) -> None:
        """Takes the recorder's frames; returns at once."""
        if not self.connected:
            return
        with self._lock:
            self._pending.extend(frames)
            while len(self._pending) >= self.CHUNK:
                chunk, self._pending = self._pending[:self.CHUNK], self._pending[self.CHUNK:]
                if len(self._ready) * self.CHUNK * chunk[0].nbytes < self.MAX_READY:
                    self._ready.append(chunk)
                else:
                    self.frames_skipped += len(chunk)

    @property
    def full(self) -> bool:
        """True while the page has enough to do; more frames may be skipped."""
        return len(self._ready) >= self.MAX_IN_FLIGHT

    def status(self) -> Dict[str, Any]:
        return {"connected": self.connected, "framesSent": self.frames_sent,
                "framesAnalysed": self.frames_acked, "framesSkipped": self.frames_skipped}

    def _take(self, all_of_it: bool) -> Optional[List[np.ndarray]]:
        with self._lock:
            if self._ready:
                return self._ready.popleft()
            if all_of_it and self._pending:
                chunk, self._pending = self._pending, []
                return chunk
            return None

    @staticmethod
    def encode(frames: Sequence[np.ndarray]) -> bytes:
        """One chunk as webSMLM reads it: an ImageJ TIFF in memory (the wire format, no file)."""
        stack = np.stack(frames)
        if stack.ndim == 4:
            stack = stack.mean(axis=3).astype(stack.dtype)
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, stack, imagej=True)
        return buffer.getvalue()

    async def serve(self, websocket) -> None:
        """One webSMLM page, until it leaves or the acquisition ends. The latest page wins."""
        await websocket.accept()
        with self._lock:
            self._connection += 1
            mine = self._connection
            self._pending = []
            self._ready.clear()
            self.frames_sent = self.frames_acked = self.frames_skipped = 0
            self._chunks_sent = self._chunks_acked = 0
            self.connected = True
        listener = asyncio.create_task(self._listen(websocket, mine))
        try:
            while not listener.done() and mine == self._connection:
                running = self.running
                chunk = None
                if self._chunks_sent - self._chunks_acked < self.MAX_IN_FLIGHT:
                    chunk = self._take(all_of_it=not running)
                if chunk is not None:
                    data = await asyncio.get_running_loop().run_in_executor(
                        None, self.encode, chunk)
                    await websocket.send_bytes(data)
                    self._chunks_sent += 1
                    self.frames_sent += len(chunk)
                elif not running and not self._ready and not self._pending:
                    await websocket.send_text('{"cmd": "stop"}')
                    await asyncio.wait({listener}, timeout=10)      # ends with its stopAck
                    break
                else:
                    await asyncio.sleep(0.02)
        finally:
            if mine == self._connection:
                self.connected = False
            listener.cancel()
            try:
                await websocket.close()
            except Exception:       # the page left first
                pass

    async def _listen(self, websocket, mine: int) -> None:
        """Counts answers; returns when the page leaves or confirms the stop."""
        while True:
            try:
                message = json.loads(await websocket.receive_text())
            except ValueError:
                continue
            except Exception:       # disconnected
                return
            if mine != self._connection:
                return
            if message.get("cmd") == "ack":
                self._chunks_acked += 1
                self.frames_acked = int(message.get("framesReceived") or 0)
            elif message.get("cmd") == "stopAck":
                return


BRIDGE = WebSMLMBridge()    # one acquisition, one page: ImSwitchServer serves it at /ws/websmlm
