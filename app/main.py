import cv2
import time
import threading
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.settings import settings
from app.camera import RTSPCamera
from app.detector import PersonDetector
from app.tracker import SimpleLineCounter

app = FastAPI(title="CCTV Analytics (YOLO + Line Counter)", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")


camera = RTSPCamera(settings.RTSP_URL)
detector = None
counter = None

state = {
    "in": 0,
    "out": 0,
    "fps": 0.0,
    "line_x": None
}

def draw_overlays(frame, line_x, annotations):
    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (0, 0, 255), 2)
    for pid, box in annotations:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)
        cv2.putText(frame, f"ID:{pid}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"IN (L->R): {state['in']}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f"OUT (R->L): {state['out']}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    return frame


def infer_loop():
    global detector, counter
    while True:
        frame = camera.read()
        if frame is None:
            time.sleep(0.02); continue

        if state["line_x"] is None:
            line_x = frame.shape[1] // 2 if settings.LINE_POSITION == "middle" else int(settings.LINE_POSITION)
            counter = SimpleLineCounter(line_x=line_x)
            state["line_x"] = line_x

        if detector is None:
            detector = PersonDetector(
                model_path=settings.MODEL_PATH,
                device=settings.DEVICE,
                img_size=settings.IMG_SIZE,
                conf=settings.CONF_THRESHOLD,
                iou=settings.IOU_THRESHOLD
            )

        dets = detector.infer(frame)
        annotations = counter.update(dets)
        state["in"] = counter.count_in
        state["out"] = counter.count_out
        state["fps"] = camera.fps

        annotated = draw_overlays(frame.copy(), counter.line_x, annotations)
        with mjpeg_lock:
            global last_jpeg
            ok, buf = cv2.imencode('.jpg', annotated)
            if ok:
                last_jpeg = buf.tobytes()

        time.sleep(0.001)


@app.on_event("startup")
def on_start():
    camera.start()
    threading.Thread(target=infer_loop, daemon=True).start()


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"ok": True, "fps": state["fps"], "counters": {"in": state["in"], "out": state["out"]}}


mjpeg_lock = threading.Lock()
last_jpeg: bytes = b""

@app.get("/stream.mjpg")
def stream_mjpg():
    def gen():
        boundary = b"--frame\r\n"
        while True:
            with mjpeg_lock:
                frame = last_jpeg
            if frame:
                yield boundary
                yield b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.03)
    return Response(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws_stats(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            payload = {
                "fps": round(state["fps"], 1),
                "in": state["in"],
                "out": state["out"],
                "line_x": state["line_x"]
            }
            await ws.send_json(payload)
            await ws.receive_text()
    except WebSocketDisconnect:
        return
