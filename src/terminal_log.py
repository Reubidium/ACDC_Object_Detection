"""Keep the Python console output and result summaries for one experiment step."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import logging
import re
import sys
import traceback


class _Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log
        self.frames = {}

    def progress(self, bar_id, frame):
        """Ultralytics sends each redraw here, then an empty frame when the bar closes."""
        forward = getattr(self.terminal, "progress", None)
        if forward is None:
            self.terminal.write(frame)
        else:
            forward(bar_id, frame)
        if self.log.closed:
            return
        if frame:
            self.frames[bar_id] = frame
        else:
            self.finish_bar(bar_id)

    def finish_bar(self, bar_id):
        frame = self.frames.pop(bar_id, "")
        if frame:
            self.save(frame.strip("\r\n") + "\n")

    def finish(self):
        for bar_id in list(self.frames):
            self.finish_bar(bar_id)

    def save(self, text):
        clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
        self.log.write(clean.replace("\r\n", "\n").replace("\r", "\n"))
        self.log.flush()

    def write(self, text):
        count = self.terminal.write(text)
        if text and not self.log.closed:
            # Some libraries redraw a single bar with carriage returns instead.
            if text.startswith("\r") and "\n" not in text:
                if text not in ("\r", "\r\x1b[K") and text.strip():
                    self.frames[None] = text
            else:
                self.finish_bar(None)
                self.save(text)
        return count

    def flush(self):
        self.terminal.flush()
        if not self.log.closed:
            self.log.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def console_handlers():
    loggers = [logging.getLogger(), *logging.root.manager.loggerDict.copy().values()]
    return {h for logger in loggers if isinstance(logger, logging.Logger)
            for h in logger.handlers if isinstance(h, logging.StreamHandler)}


@contextmanager
def terminal_log(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        stdout, stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        # Trainers may bind their console handlers before or during a training stage.
        handlers = console_handlers()
        try:
            for handler in handlers:
                if handler.stream is sys.stdout or handler.stream is sys.stderr:
                    handler.setStream(stdout if handler.stream is sys.stdout else stderr)
            with redirect_stdout(stdout), redirect_stderr(stderr):
                print(f"\n[{datetime.now().astimezone().isoformat()}] Log: {path}", flush=True)
                try:
                    yield
                finally:
                    stdout.finish()
                    stderr.finish()
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:
            for handler in handlers | console_handlers():
                if handler.stream is stdout or handler.stream is stderr:
                    handler.setStream(handler.stream.terminal)


def print_results(path):
    print(f"\n{path.name}\n{path.read_text(encoding='utf-8').rstrip()}", flush=True)
