import threading
import requests
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QPixmap
from src.data_engine.annotator.config import MAX_CACHE_SIZE, PREFETCH_LOOKAHEAD

class FrameCache:
    def __init__(self, max_size: int = MAX_CACHE_SIZE):
        self._cache: dict[int, QPixmap] = {}
        self._lock = threading.Lock()
        self._max_size = max_size

    def get(self, idx: int) -> QPixmap | None:
        with self._lock: return self._cache.get(idx)

    def put(self, idx: int, pixmap: QPixmap) -> None:
        with self._lock:
            self._cache[idx] = pixmap
            if len(self._cache) > self._max_size:
                farthest = max(self._cache.keys(), key=lambda k: abs(k - idx))
                del self._cache[farthest]

    def clear(self) -> None:
        with self._lock: self._cache.clear()

    def __contains__(self, idx: int) -> bool:
        with self._lock: return idx in self._cache


class PrefetchWorker(threading.Thread):
    def __init__(self, cache: FrameCache, frame_paths: list[str]):
        super().__init__(daemon=True)
        self._cache = cache
        self._frame_paths = frame_paths
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._start_idx: int = 0
        self._direction: int = 1
        self._stop_flag: bool = False
        self._pending_restart: bool = False

    def restart(self, start_idx: int, direction: int) -> None:
        with self._condition:
            self._start_idx = start_idx
            self._direction = direction
            self._pending_restart = True
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stop_flag = True
            self._condition.notify_all()

    def run(self) -> None:
        while True:
            with self._condition:
                while not self._pending_restart and not self._stop_flag: 
                    self._condition.wait()
                if self._stop_flag: return
                start = self._start_idx
                direction = self._direction
                self._pending_restart = False
                
            total = len(self._frame_paths)
            for offset in range(PREFETCH_LOOKAHEAD):
                with self._condition:
                    if self._pending_restart or self._stop_flag: break
                idx = start + offset * direction
                if idx < 0 or idx >= total: break
                if idx not in self._cache:
                    pixmap = QPixmap(self._frame_paths[idx])
                    if not pixmap.isNull(): 
                        self._cache.put(idx, pixmap)


class APIWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, api_url: str, frame_paths: list[str]):
        super().__init__()
        self.api_url = api_url.rstrip('/')
        self.frame_paths = frame_paths

    def run(self):
        file_objs = []
        try:
            files_to_send = []
            for i, path in enumerate(self.frame_paths):
                f = open(path, 'rb')
                file_objs.append(f)
                files_to_send.append(('files', (f'frame_{i}.jpg', f, 'image/jpeg')))
                
            response = requests.post(f"{self.api_url}/process_clip", files=files_to_send)
            response.raise_for_status()
            self.finished.emit(response.json())
        except Exception as e: 
            self.error.emit(str(e))
        finally:
            for f in file_objs: 
                f.close()