"""
Implementación de referencia (Python + onnxruntime) del pipeline que ejecuta
web/app.js en el navegador. Sirve para validar los modelos ONNX y el pre/post-
procesado frente al backend real.

  python web/tools/reference_pipeline.py web/models api-gateway/frontend/ejemplos/*.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CONF, IOU, MARGIN, THRESHOLD, SIZE = 0.4, 0.7, 0.1, 0.9, 640


def letterbox(img):
    """Igual que Ultralytics (auto=True): escala a 640 y rellena solo hasta múltiplo de 32."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    tw, th = nw + (-nw) % 32, nh + (-nh) % 32
    px, py = (tw - nw) / 2, (th - nh) / 2
    top, left = round(py - 0.1), round(px - 0.1)
    out = np.full((th, tw, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def nms(boxes, scores):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter)
        order = order[1:][iou <= IOU]
    return keep


def detect(sess, img):
    lb, r, dx, dy = letterbox(img)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = sess.run(None, {'images': x})[0][0]           # (20, N): cx, cy, w, h, conf, 5 puntos
    m = out[4] > CONF
    cx, cy, w, h = out[0, m], out[1, m], out[2, m], out[3, m]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = nms(boxes, out[4, m])
    H, W = img.shape[:2]
    faces = []
    for b in boxes[keep]:
        x1 = np.clip((b[0] - dx) / r, 0, W); y1 = np.clip((b[1] - dy) / r, 0, H)
        x2 = np.clip((b[2] - dx) / r, 0, W); y2 = np.clip((b[3] - dy) / r, 0, H)
        faces.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
    return faces


def age_input(img, x, y, w, h):
    H, W = img.shape[:2]
    m = int(min(w, h) * MARGIN)
    crop = img[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
    # El backend guarda el recorte como JPEG (calidad 95) antes de clasificarlo
    crop = cv2.imdecode(cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], cv2.IMREAD_COLOR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    ch, cw = crop.shape[:2]
    s = max(ch, cw)
    t, l = (s - ch) // 2, (s - cw) // 2
    crop = cv2.copyMakeBorder(crop, t, s - ch - t, l, s - cw - l, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (224, 224)).astype(np.float32)


if __name__ == '__main__':
    models = Path(sys.argv[1])
    yolo = ort.InferenceSession(str(models / 'yolov8n-face.onnx'))
    ages = {k: ort.InferenceSession(str(models / f'age_classifier{k}.onnx')) for k in ['', '.int8']}
    for path in sys.argv[2:]:
        img = cv2.imread(path)
        faces = detect(yolo, img)
        batch = np.stack([age_input(img, *f) for f in faces]) if faces else None
        res = {}
        for k, s in ages.items():
            res[k] = s.run(None, {s.get_inputs()[0].name: batch})[0].ravel() if faces else np.array([])
        print('   cajas:', [[x, y, x + w, y + h] for x, y, w, h in faces])
        print(f'{Path(path).name}: {len(faces)} caras | menores fp32={int((res[""] >= THRESHOLD).sum())} '
              f'int8={int((res[".int8"] >= THRESHOLD).sum())} | max |diff|={np.abs(res[""] - res[".int8"]).max() if faces else 0:.3f}')
        print('   fp32:', np.round(res[''], 3).tolist())
        print('   int8:', np.round(res['.int8'], 3).tolist())
