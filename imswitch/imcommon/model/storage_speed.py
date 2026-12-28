"""How fast a drive takes the images of a scan."""
import os
import time
import uuid

# A colour image of the FRAME's camera (3072 x 2048 px, 3 bytes per pixel)
IMAGE_MB = 18


def measure_write_speed(folder: str, seconds: float = 10.0, image_mb: float = IMAGE_MB) -> dict:
    """Write image-sized files to ``folder`` for ``seconds`` and delete them again.

    Each file is forced onto the drive (fsync) before the next: the operating system takes data
    into memory first, and a short test would measure that. The slowest image matters as well as
    the average: SD cards and USB sticks pause for seconds at times, and the scan's buffer has
    to bridge it. A stick also gets slower in a long scan, once its fast cache is full.
    """
    data = os.urandom(int(image_mb * 1e6))
    path = os.path.join(folder, f".imswitch_speed_test_{uuid.uuid4().hex}")
    times = []
    start = time.perf_counter()
    try:
        while not times or time.perf_counter() - start < seconds:
            t0 = time.perf_counter()
            with open(path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            times.append(time.perf_counter() - t0)
    finally:
        if os.path.exists(path):
            os.remove(path)
    return {
        "writeMBs": round(len(times) * len(data) / 1e6 / sum(times), 1),
        "imageMB": image_mb,
        "images": len(times),
        "imageS": round(sum(times) / len(times), 2),
        "slowestImageS": round(max(times), 2),
        "seconds": round(time.perf_counter() - start, 1),
    }
