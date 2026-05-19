from __future__ import annotations

import csv
import os
import time
from typing import TextIO


class EventLogger:
    def __init__(self, output_path: str) -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.output_path = output_path
        self.file: TextIO = open(output_path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)

        if os.path.getsize(output_path) == 0:
            self.writer.writerow(["timestamp", "target", "behavior"])
            self.file.flush()

    def log_event(self, target: str, behavior: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        self.writer.writerow([ts, target, behavior])
        self.file.flush()

    def close(self) -> None:
        self.file.close()
