"""적응형 해상도 추론과 비교 실험 (2026-12-02).

기존 best.pt를 그대로 사용한다. 학습은 하지 않는다.
640으로 먼저 예측하고, 작은 사람이 있거나 사람이 하나도 잡히지 않은 이미지만 1280으로 다시 예측한다.

비교하는 방법
  base640   : 기존 방식. 모든 이미지를 640으로 예측
  full1280  : 모든 이미지를 1280으로 예측
  zoom      : 사람 박스 윗부분을 원본에서 잘라 다시 예측 (시도했지만 채택하지 않음)
  zoom_sel  : 작은 사람만 잘라서 다시 예측 (시도했지만 채택하지 않음)
  adaptive  : 적응형 해상도 (채택)

채점은 scripts/ppe_eval.py의 evaluate_image를 그대로 쓴다.
(신뢰도 0.25, IoU 0.5, 같은 클래스끼리 신뢰도 높은 예측부터 1:1 연결)

실행 예
  python scripts/adaptive_resolution.py --data <construction-ppe 폴더> --weights best.pt --out results/adaptive_2026-12-02
"""
import argparse
import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from ppe_eval import evaluate_image

CONF = 0.25


def read_labels(path, width, height):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            cls, cx, cy, bw, bh = map(float, line.split())
            rows.append(dict(cls=int(cls), box=[(cx - bw / 2) * width, (cy - bh / 2) * height,
                                               (cx + bw / 2) * width, (cy + bh / 2) * height]))
    return rows


class Runner:
    def __init__(self, weights, device):
        self.model = YOLO(weights)
        self.device = device
        names = {v: k for k, v in self.model.names.items()}
        self.NH, self.P = names["no_helmet"], names["Person"]

    def predict(self, img, imgsz, conf=CONF):
        r = self.model.predict(img, imgsz=imgsz, conf=conf, device=self.device, verbose=False)
        return r

    @staticmethod
    def to_list(r, ox=0, oy=0):
        return [dict(cls=int(c), conf=float(s), box=[b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy])
                for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    @staticmethod
    def nms(preds, iou):
        if not preds:
            return preds
        b = torch.tensor([p["box"] for p in preds])
        s = torch.tensor([p["conf"] for p in preds])
        c = torch.tensor([p["cls"] for p in preds])
        return [preds[i] for i in batched_nms(b, s, c, iou).tolist()]

    # ---- 기준 방법 ----
    def base640(self, img):
        return self.to_list(self.predict(img, 640)[0]), 0

    def full1280(self, img):
        return self.to_list(self.predict(img, 1280)[0]), 0

    # ---- 시도했지만 채택하지 않은 방법: 사람 영역 확대 ----
    def _zoom(self, img, small=None, crop_conf=CONF, nms_iou=0.5, drop_edge=False):
        H, W = img.shape[:2]
        preds = self.to_list(self.predict(img, 640)[0])
        crops, offs, sizes = [], [], []
        for p in preds:
            if p["cls"] != self.P:
                continue
            x1, y1, x2, y2 = p["box"]
            bw, bh = x2 - x1, y2 - y1
            if small is not None and bh > small * H:
                continue
            cx1, cx2 = int(max(0, x1 - .15 * bw)), int(min(W, x2 + .15 * bw))
            cy1, cy2 = int(max(0, y1 - .15 * bh)), int(min(H, y1 + .5 * bh))
            if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
                crops.append(img[cy1:cy2, cx1:cx2])
                offs.append((cx1, cy1))
                sizes.append((cx2 - cx1, cy2 - cy1))
        if crops:
            for r, (ox, oy), (cw, ch) in zip(self.predict(crops, 640, crop_conf), offs, sizes):
                for q in self.to_list(r):
                    bx = q["box"]
                    if drop_edge and (bx[0] < 2 or bx[1] < 2 or bx[2] > cw - 2 or bx[3] > ch - 2):
                        continue
                    q["box"] = [bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy]
                    preds.append(q)
        return self.nms(preds, nms_iou), len(crops)

    def zoom(self, img):
        return self._zoom(img)

    def zoom_sel(self, img):
        return self._zoom(img, small=0.35, crop_conf=0.4, nms_iou=0.4, drop_edge=True)

    # ---- 채택한 방법: 적응형 해상도 ----
    def adaptive(self, img, small=0.35):
        """640 예측에서 작은 사람(높이 < small × 이미지 높이)이 있거나 사람이 없으면 1280으로 다시 예측.
        반환값의 두 번째 값은 1280 전환 여부(1/0)."""
        H = img.shape[0]
        preds = self.to_list(self.predict(img, 640)[0])
        persons = [p for p in preds if p["cls"] == self.P]
        need_hi = len(persons) == 0 or any((p["box"][3] - p["box"][1]) < small * H for p in persons)
        if need_hi:
            preds = self.to_list(self.predict(img, 1280)[0])
        return preds, int(need_hi)


def score(runner, method, images, label_dir):
    rows = []
    for ip in images:
        img = cv2.imread(str(ip))
        H, W = img.shape[:2]
        gt = read_labels(label_dir / (ip.stem + ".txt"), W, H)
        group = "source-" if ip.stem.startswith("source-") else "ultralytics-"
        t = time.time()
        pred, extra = method(img)
        dt = time.time() - t
        gs, ps = evaluate_image(gt, pred)
        g = [x for x in gs if x["cls"] == runner.NH]
        p = [x for x in ps if x["cls"] == runner.NH]
        tp = sum(x["status"] == "TP" for x in g)
        rows.append(dict(img=ip.name, group=group, TP=tp, FN=len(g) - tp,
                         FP=sum(x["status"] == "FP" for x in p), seconds=dt, extra=extra))
    return rows


def summarize(df, keys):
    t = df.groupby(keys)[["TP", "FN", "FP"]].sum()
    t["recall"] = (t.TP / (t.TP + t.FN)).round(3)
    t["precision"] = (t.TP / (t.TP + t.FP)).round(3)
    return t.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="images/val, labels/val 이 있는 construction-ppe 폴더")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="results/adaptive_2026-12-02")
    ap.add_argument("--device", default=0 if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in (root / "images/val").iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"])
    runner = Runner(args.weights, args.device)
    runner.adaptive(cv2.imread(str(images[0])))  # 시간 측정 전 예열

    methods = dict(base640=runner.base640, full1280=runner.full1280, zoom=runner.zoom,
                   zoom_sel=runner.zoom_sel, adaptive=runner.adaptive)
    rows = []
    for name, fn in methods.items():
        print("method", name, flush=True)
        rows += [dict(method=name, **r) for r in score(runner, fn, images, root / "labels/val")]
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    summarize(df, ["method"]).to_csv(out / "comparison_by_method.csv", index=False)
    summarize(df, ["method", "group"]).to_csv(out / "comparison_by_group.csv", index=False)
    df.groupby("method")[["seconds", "extra"]].mean().round(3).reset_index().to_csv(out / "time.csv", index=False)

    sweep = []
    for small in [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
        r = pd.DataFrame(score(runner, lambda im: runner.adaptive(im, small), images, root / "labels/val"))
        tp, fn, fp = r.TP.sum(), r.FN.sum(), r.FP.sum()
        sweep.append(dict(small=small, recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3),
                          switch_ratio=round(r.extra.mean(), 2), seconds=round(r.seconds.mean(), 3)))
    pd.DataFrame(sweep).to_csv(out / "small_sweep.csv", index=False)
    print(summarize(df, ["method"]).to_string(index=False))


if __name__ == "__main__":
    main()
