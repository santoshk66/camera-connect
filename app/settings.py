import os
from dotenv import load_dotenv

load_dotenv()

def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)

class Settings:
    RTSP_URL: str = _env("RTSP_URL", "")
    MODEL_PATH: str = _env("MODEL_PATH", "yolov8n.pt")
    IMG_SIZE: int = int(_env("IMG_SIZE", "320"))
    DISPLAY_SCALE: float = float(_env("DISPLAY_SCALE", "0.75"))
    CONF_THRESHOLD: float = float(_env("CONF_THRESHOLD", "0.35"))
    IOU_THRESHOLD: float = float(_env("IOU_THRESHOLD", "0.45"))
    LINE_POSITION: str = _env("LINE_POSITION", "middle")
    DEVICE: str = _env("DEVICE", "auto")  # auto | cuda | cpu

settings = Settings()
