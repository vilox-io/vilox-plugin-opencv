"""vision.template v1, using OpenCV for matching, scaling, peaks and NMS."""
import base64
import math

import cv2
import numpy as np


def initialize(root):
    cv2.setNumThreads(1)
    if not cv2.__version__.startswith("4."):
        raise RuntimeError("OPENCV_VERSION_UNSUPPORTED")


def decode(value, mode):
    data = np.frombuffer(base64.b64decode(value, validate=True), dtype=np.uint8)
    image = cv2.imdecode(data, mode)
    if image is None or image.dtype != np.uint8:
        raise ValueError("IMAGE_INVALID")
    return image


def region(image, rect):
    height, width = image.shape[:2]
    if rect is None:
        return image, 0, 0
    x, y, w, h = (rect[k] for k in ("x", "y", "width", "height"))
    if w < 0 or h < 0:
        raise ValueError("TEMPLATE_REGION_INVALID")
    left, top = max(0, math.floor(x)), max(0, math.floor(y))
    right, bottom = max(0, math.ceil(x + w)), max(0, math.ceil(y + h))
    return image[top:bottom, left:right], left, top


def infer(request):
    options = request.get("options", {})
    threshold = options.get("threshold", 0.7)
    overlap = options.get("nmsThreshold", 0.3)
    limit = options.get("maxMatches", 10)
    scales = options.get("scales", [options.get("scale", 1)])
    if not -1 <= threshold <= 1 or not 0 <= overlap <= 1 or type(limit) is not int or limit < 1:
        raise ValueError("TEMPLATE_OPTIONS_INVALID")
    if not scales or any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("TEMPLATE_SCALE_INVALID")
    image, left, top = region(decode(request["screenshot"], cv2.IMREAD_GRAYSCALE), options.get("region"))
    template = decode(request["template"], cv2.IMREAD_UNCHANGED)
    alpha = None
    if template.ndim == 3:
        if template.shape[2] == 4:
            alpha = template[:, :, 3].astype(np.float32) / 255
        template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    if not image.size or not np.ptp(image):
        return {"matches": []}
    boxes, scores, factors = [], [], []
    seen = set()
    for scale in scales:
        w, h = [max(1, math.floor(n * scale + 0.5)) for n in template.shape[::-1]]
        if w > image.shape[1] or h > image.shape[0] or (w, h) in seen:
            continue
        seen.add((w, h))
        target = cv2.resize(template, (w, h))
        mask = cv2.resize(alpha, (w, h)) if alpha is not None else None
        visible = target if mask is None else target[mask > 0]
        if not visible.size or not np.ptp(visible):
            raise ValueError("TEMPLATE_DEGENERATE")
        response = cv2.matchTemplate(image, target, cv2.TM_CCOEFF_NORMED, mask=mask)
        response[~np.isfinite(response)] = -2
        np.minimum(response, 1, out=response)
        if threshold <= 0 or mask is not None:
            # Constant windows have undefined normalized correlation. OpenCV
            # may report zero or a finite rounding artifact for these windows.
            kernel = np.ones((h, w), np.uint8)
            high = cv2.dilate(image, kernel, anchor=(0, 0))
            low = cv2.erode(image, kernel, anchor=(0, 0))
            response[(high == low)[:response.shape[0], :response.shape[1]]] = -2
        if limit == 1:
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score >= threshold:
                boxes.append([x + left, y + top, w, h])
                scores.append(score)
                factors.append(scale)
            continue
        peaks = (response >= threshold) & (response == cv2.dilate(response, np.ones((3, 3), np.uint8)))
        for y, x in zip(*np.nonzero(peaks)):
            boxes.append([int(x) + left, int(y) + top, w, h])
            scores.append(float(response[y, x]))
            factors.append(scale)
    matches = []
    if boxes:
        # OpenCV's NMS requires positive scores and a strict minimum.
        # Vilox suppresses positive IoU >= threshold. OpenCV keeps equality
        # and computes overlap as one minus a float32 Jaccard distance.
        boundary = np.float32(1) - np.float32(1 - overlap)
        cutoff = float(np.nextafter(boundary, np.float32(0)))
        keep = cv2.dnn.NMSBoxes(boxes, [s + 2 for s in scores], 0, cutoff)
        for i in keep[:limit]:
            x, y, w, h = boxes[i]
            matches.append({"bounds": dict(x=x, y=y, width=w, height=h),
                            "center": dict(x=x + w / 2, y=y + h / 2),
                            "score": scores[i], "scale": factors[i]})
    return {"matches": matches}
