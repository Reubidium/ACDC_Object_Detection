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

    def write(self, text):
        count = self.terminal.write(text)
        if not self.log.closed:
            # Keep progress updates readable in plain-text viewers.
            self.log.write(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).replace("\r", "\n"))
            self.log.flush()
        return count

    def flush(self):
        self.terminal.flush()
        if not self.log.closed:
            self.log.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


@contextmanager
def terminal_log(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        stdout, stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        # Trainers may bind their console handlers before the script starts logging.
        loggers = [logging.getLogger(), *logging.root.manager.loggerDict.copy().values()]
        handlers = {h for logger in loggers if isinstance(logger, logging.Logger)
                    for h in logger.handlers if isinstance(h, logging.StreamHandler)}
        changed = {}
        try:
            for handler in handlers:
                if handler.stream is sys.stdout or handler.stream is sys.stderr:
                    changed[handler] = handler.stream
                    handler.setStream(stdout if handler.stream is sys.stdout else stderr)
            with redirect_stdout(stdout), redirect_stderr(stderr):
                print(f"\n[{datetime.now().astimezone().isoformat()}] Log: {path}", flush=True)
                yield
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:
            for handler, stream in changed.items():
                handler.setStream(stream)


def print_results(path):
    print(f"\n{path.name}\n{path.read_text(encoding='utf-8').rstrip()}", flush=True)
