"""Exercise the shipped vision.template action on generated images."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def encode(image):
    ok, payload = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Cannot encode test frame")
    return base64.b64encode(payload).decode("ascii")


def verify(launch):
    def query(screen, target, **options):
        request = {"screenshot": encode(screen), "template": encode(target), "options": options}
        return subprocess.run([launch, "infer"], input=json.dumps(request), text=True,
                              capture_output=True, timeout=30)

    def match(screen, target, **options):
        response = query(screen, target, **options)
        if response.returncode:
            raise RuntimeError(response.stderr)
        return json.loads(response.stdout)["matches"]

    patch = np.array([[5, 80, 160], [110, 244, 33], [12, 210, 100]], np.uint8)
    screen = np.full((350, 640), 120, np.uint8)
    screen[4:7, 8:11] = patch
    screen[280:286, 521:527] = cv2.resize(patch, (6, 6))
    hits = match(screen, patch, scales=[1, 2], threshold=0.99)
    assert {(hit["bounds"]["x"], hit["bounds"]["y"], hit["scale"]) for hit in hits} == {
        (8, 4, 1), (521, 280, 2)
    }
    assert hits[0]["score"] >= hits[1]["score"]
    assert all(hit["center"]["x"] == hit["bounds"]["x"] + hit["bounds"]["width"] / 2
               for hit in hits)
    area = dict(x=480, y=255, width=500, height=200)
    hits = match(screen, patch, region=area, scale=2, threshold=0.99)
    assert len(hits) == 1 and hits[0]["center"] == {"x": 524, "y": 283}
    assert not match(screen, patch, region=dict(x=0, y=0, width=0, height=30))
    assert not match(patch, screen)
    assert not match(np.full_like(screen, 120), patch, threshold=-1, maxMatches=1)
    assert match(screen, patch, threshold=-1, maxMatches=1)[0]["center"] == {"x": 9.5, "y": 5.5}

    masked = np.zeros((5, 5, 4), np.uint8)
    masked[1:4, 1:4, :3] = patch[:, :, None]
    masked[1:4, 1:4, 3] = 255
    hits = match(screen, masked, threshold=0.9999)
    assert len(hits) == 1 and hits[0]["bounds"] == dict(x=7, y=3, width=5, height=5)

    changed = patch.copy()
    changed[1, 1] = 110
    expected = np.corrcoef(patch.ravel(), changed.ravel())[0, 1]
    assert abs(match(changed, patch, threshold=-1)[0]["score"] - expected) < 1e-5
    assert not match(changed, patch, threshold=0.999)
    line = np.array([[0, 100, 0, 100, 0]], np.uint8)
    assert len(match(line, line[:, :3], nmsThreshold=0.3)) == 2
    assert len(match(line, line[:, :3], nmsThreshold=0.2)) == 1
    assert len(match(line, line[:, :3], nmsThreshold=0.2001)) == 2
    distinct = np.array([[0, 100, 0, 0, 100, 0]], np.uint8)
    assert len(match(distinct, line[:, :3], nmsThreshold=0)) == 2

    for invalid in (np.zeros_like(patch), np.zeros_like(masked)):
        assert query(screen, invalid).returncode != 0
    for options in ({"scale": 0}, {"scales": []}, {"threshold": 2},
                    {"nmsThreshold": 2}, {"maxMatches": 0}):
        assert query(screen, patch, **options).returncode != 0, options


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", type=Path, help="Path to the installed plugin launcher")
    verify(parser.parse_args().launch.resolve(strict=True))
    print("OpenCV packaged provider checks passed")
