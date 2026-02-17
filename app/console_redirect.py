"""Console capture for in-app training log: logging handler (preferred) or stdout redirect (legacy)."""
from __future__ import annotations

import logging
import re
import sys
from queue import Queue
from typing import Optional

# Убираем ANSI-последовательности (например \x1b[K — erase to end of line), чтобы в консоли не было мусора
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\[?[0-9;]*[a-zA-Z]?")


def strip_ansi(text: str) -> str:
    """Удаляет ANSI escape-последовательности из строки."""
    return _ANSI_ESCAPE_RE.sub("", text)


class QueueWriter:
    """Writes to a queue (each write is one put); original stream can be preserved."""

    def __init__(self, queue: Queue, original: Optional[object] = None) -> None:
        self._queue = queue
        self._original = original
        self._buffer: list[str] = []

    def write(self, data: str) -> None:
        if not isinstance(data, str):
            data = str(data)
        if self._original is not None and hasattr(self._original, "write"):
            self._original.write(data)
        # buffer and put by lines so UI gets full lines
        for c in data:
            if c == "\r":
                continue
            if c == "\n":
                line = strip_ansi("".join(self._buffer))
                self._buffer.clear()
                if line:
                    self._queue.put(line)
            else:
                self._buffer.append(c)
        if self._buffer and (data.endswith("\n") or len(data) > 0):
            # no newline at end - put rest on flush or next write
            pass

    def flush(self) -> None:
        if self._buffer:
            line = strip_ansi("".join(self._buffer))
            self._buffer.clear()
            if line:
                self._queue.put(line)
        if self._original is not None and hasattr(self._original, "flush"):
            self._original.flush()


def redirect_stdout_stderr_to_queue(queue: Queue, also_keep_original: bool = False) -> tuple[object, object]:
    """Replace sys.stdout and sys.stderr with QueueWriter. Returns (old_stdout, old_stderr)."""
    old_out, old_err = sys.stdout, sys.stderr
    orig_out = old_out if also_keep_original else None
    orig_err = old_err if also_keep_original else None
    sys.stdout = QueueWriter(queue, orig_out)
    sys.stderr = QueueWriter(queue, orig_err)
    return old_out, old_err


def restore_stdout_stderr(old_stdout: object, old_stderr: object) -> None:
    """Restore previous sys.stdout and sys.stderr."""
    sys.stdout = old_stdout
    sys.stderr = old_stderr


class TrainingLogHandler(logging.Handler):
    """
    Logging handler that pushes log records to a queue for the in-app console.
    Use this instead of redirecting sys.stdout (Part 3.8): no global stream mutation.
    """

    def __init__(self, queue: Queue) -> None:
        super().__init__()
        self._queue = queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            if msg:
                self._queue.put(strip_ansi(msg))
        except Exception:
            self.handleError(record)


def attach_training_log_handler(queue: Queue) -> list[tuple[logging.Logger, TrainingLogHandler]]:
    """
    Attach TrainingLogHandler to root and ultralytics loggers. Returns list of
    (logger, handler) so caller can remove them in finally.
    """
    handler = TrainingLogHandler(queue)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(message)s"))
    attached: list[tuple[logging.Logger, TrainingLogHandler]] = []
    for name in ("", "ultralytics"):
        logger = logging.getLogger(name) if name else logging.getLogger()
        logger.addHandler(handler)
        attached.append((logger, handler))
    return attached


def detach_training_log_handler(attached: list[tuple[logging.Logger, TrainingLogHandler]]) -> None:
    """Remove handlers added by attach_training_log_handler."""
    for logger, handler in attached:
        try:
            logger.removeHandler(handler)
        except Exception:
            pass
