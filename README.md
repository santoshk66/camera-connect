# CCTV Analytics (YOLO + Line Counter) — FastAPI

A ready-to-run app to pull an **RTSP** camera/NVR stream, run **YOLOv8 person detection**, and do **IN/OUT** line-cross counts. It serves a web dashboard (MJPEG + live stats via WebSocket).

## 1) Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env     # then edit RTSP_URL and others
uvicorn app.main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

## 2) Environment (.env)
```
RTSP_URL=rtsp://USER:PASS@CAMERA_IP:554/path
MODEL_PATH=yolov8n.pt
IMG_SIZE=320
DISPLAY_SCALE=0.75
CONF_THRESHOLD=0.35
IOU_THRESHOLD=0.45
LINE_POSITION=middle   # or pixel value like 640
DEVICE=auto            # auto | cuda | cpu
```

## 3) Docker / Render deploy

Build locally:
```bash
docker build -t cctv-analytics .
docker run -p 8000:8000 --env-file .env cctv-analytics
```

Render:
- Push to GitHub, connect repository in Render as **Web Service** (Docker).
- Set environment variables from `.env` in Render dashboard.
- Port: 8000.

## Notes
- Test your RTSP in VLC first.
- If your password has `@`, `:`, or `#`, URL-encode it.
- If your camera is on a LAN and your service is on Render, the service can't reach it unless you use VPN/port-forward/on-prem gateway.
