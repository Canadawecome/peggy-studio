"""Download only the two pinned public model files into a per-user cache."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from peggy_span import MODEL_SHA256

CACHE = Path.home() / ".cache" / "peggy-studio"
SPAN = "https://raw.githubusercontent.com/jcj83429/upscaling/main/2xLiveActionV1_SPAN/2xLiveActionV1_SPAN_490000.onnx"
YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx"
YUNET_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"


def fetch(directory, url, digest):
    path = Path(directory).expanduser() / url.rsplit("/", 1)[1]
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected model checksum. Check or move {path} before retrying.")
        return path
    print(f"Fetching {url}", flush=True)
    with urlopen(url, timeout=45) as stream:
        content = stream.read(4 * 1024 * 1024)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Model download failed SHA-256 verification: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(content)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def models(directory=CACHE):
    return fetch(directory, SPAN, MODEL_SHA256), fetch(directory, YUNET, YUNET_SHA256)


if __name__ == "__main__":
    for model in models():
        print(model)
