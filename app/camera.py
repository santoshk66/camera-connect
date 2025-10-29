import cv2
import threading
import time
from typing import Optional

class RTSPCamera:
    def __init__(self, url: str, buffersize: int = 1):
        self.url = url
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.buffersize = buffersize
        self.width = None
        self.height = None
        self.fps = 0.0

    def start(self):
        self.running = True
        t = threading.Thread(target=self._reader, daemon=True)
        t.start()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def _reader(self):
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffersize)
        if not self.cap.isOpened():
            print("[❌] Failed to open RTSP stream", self.url)
            self.running = False
            return

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        last = time.time()

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = frame
            now = time.time()
            dt = now - last
            if dt > 0:
                self.fps = 1.0 / dt
            last = now

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()
