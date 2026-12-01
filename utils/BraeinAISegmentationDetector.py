"""
BraeinAISegmentationDetector.py - Self-contained TorchScript Segmentation & Road
Extraction Python Raster Function for ArcGIS Pro (`Detect Objects Using Deep
Learning` and `Classify Pixels Using Deep Learning`).

Handles fixed-size traced TorchScript models (e.g. SAM-Road 256x256, U-Net
256x256 / 512x512) cleanly over arbitrary ArcGIS Pro pixelBlock shapes via
overlapping sliding-window inference, contour extraction with interior holes,
and optional pixel classification.
"""

import json
import os
import numpy as np


class GeometryType:
    Point = 1
    Multipoint = 2
    Polyline = 3
    Polygon = 4


_FIELDS = {
    "fields": [
        {"name": "OID", "type": "esriFieldTypeOID", "alias": "OID"},
        {"name": "Class", "type": "esriFieldTypeString", "alias": "Class"},
        {"name": "Confidence", "type": "esriFieldTypeDouble", "alias": "Confidence"},
        {"name": "Shape", "type": "esriFieldTypeGeometry", "alias": "Shape"},
    ]
}


def _polygon_area(ring):
    n = len(ring)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += ring[i][0] * ring[j][1] - ring[j][0] * ring[i][1]
    return abs(area) * 0.5


def _rdp_simplify(points, epsilon=1.2):
    if len(points) <= 2:
        return points
    p1 = np.array(points[0], dtype=float)
    p2 = np.array(points[-1], dtype=float)
    line_vec = p2 - p1
    line_len = float(np.linalg.norm(line_vec))
    pts_arr = np.array(points[1:-1], dtype=float)
    if line_len == 0.0:
        dists = np.linalg.norm(pts_arr - p1, axis=1)
    else:
        unit = line_vec / line_len
        diffs = pts_arr - p1
        projs = np.dot(diffs, unit)
        perp = pts_arr - (p1 + np.outer(projs, unit))
        dists = np.linalg.norm(perp, axis=1)
    max_idx = int(np.argmax(dists))
    if float(dists[max_idx]) > epsilon:
        left = _rdp_simplify(points[:max_idx + 2], epsilon)
        right = _rdp_simplify(points[max_idx + 1:], epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def _extract_polygon_rings(mask_u8, epsilon=1.2, min_area=8.0):
    """Extract list of polygon ring-lists (outer ring + optional holes) from binary uint8 mask."""
    polygons = []
    h_mask, w_mask = mask_u8.shape[:2]

    def _snap_pts(arr_pts):
        pts = []
        for pt in arr_pts:
            px = float(w_mask) if float(pt[0][0]) >= (w_mask - 1) else float(pt[0][0])
            py = float(h_mask) if float(pt[0][1]) >= (h_mask - 1) else float(pt[0][1])
            pts.append([px, py])
        return pts

    try:
        import cv2
        n_comp, comp_labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        for cid in range(1, n_comp):
            if int(comp_stats[cid, cv2.CC_STAT_AREA]) < min_area:
                continue
            comp_mask = (comp_labels == cid).astype(np.uint8)
            contours, hierarchy = cv2.findContours(comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            if hierarchy is not None and len(hierarchy) > 0:
                hier = hierarchy[0]
                for idx, cnt in enumerate(contours):
                    if hier[idx][3] != -1 or cv2.contourArea(cnt) < min_area:
                        continue
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    outer = _snap_pts(approx)
                    if len(outer) < 3:
                        continue
                    if outer[0] != outer[-1]:
                        outer.append(outer[0])
                    rings = [outer]
                    child = int(hier[idx][2])
                    while child != -1:
                        if cv2.contourArea(contours[child]) >= 4.0:
                            c_app = cv2.approxPolyDP(contours[child], epsilon, True)
                            hole = _snap_pts(c_app)
                            if len(hole) >= 3:
                                if hole[0] != hole[-1]:
                                    hole.append(hole[0])
                                rings.append(hole)
                        child = int(hier[child][0])
                    polygons.append((rings, comp_labels == cid))
            else:
                cnt = max(contours, key=cv2.contourArea)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                outer = _snap_pts(approx)
                if len(outer) >= 3:
                    if outer[0] != outer[-1]:
                        outer.append(outer[0])
                    polygons.append(([outer], comp_labels == cid))
        if polygons:
            return polygons
    except ImportError:
        pass

    try:
        import skimage.measure
        for c in skimage.measure.find_contours(mask_u8, 0.5):
            pts = [[float(p[1]), float(p[0])] for p in c]
            if len(pts) >= 3:
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                if _polygon_area(pts) >= min_area:
                    simp = _rdp_simplify(pts, epsilon=epsilon)
                    if len(simp) >= 4 and simp[0] == simp[-1]:
                        polygons.append(([simp], None))
    except ImportError:
        pass
    return polygons


class BraeinAISegmentationDetector:
    def __init__(self):
        self.name = "Segmentation Object Detector"
        self.description = "Braein.ai TorchScript semantic segmentation / road extraction runner."
        self.model = None
        self.json_info = None
        self.device = None
        self.score_threshold = 0.50
        self.min_size_m = 0.0
        self.max_size_m = 0.0
        self.padding = 0
        self.tytx = 256
        self.block_tile = 1024
        self.mode = "binary"

    def initialize(self, model=None, model_as_file=True, **kwargs):
        import torch

        model_arg = model if model is not None else kwargs.get("model")
        if not model_arg:
            return

        is_file = True
        if isinstance(model_arg, dict):
            self.json_info = model_arg
            is_file = False
        elif model_as_file and os.path.exists(str(model_arg)):
            with open(model_arg, "r", encoding="utf-8-sig") as f:
                self.json_info = json.load(f)
        else:
            try:
                self.json_info = json.loads(str(model_arg))
                is_file = False
            except Exception:
                with open(model_arg, "r", encoding="utf-8-sig") as f:
                    self.json_info = json.load(f)

        device_id = kwargs.get("device", None)
        if device_id is not None and int(device_id) >= 0 and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{int(device_id)}")
            torch.cuda.set_device(int(device_id))
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.tytx = int(self.json_info.get("ImageHeight", 256) or 256)
        self.block_tile = max(self.tytx, int(self.json_info.get("ArcGISBlockSize", 1024) or 1024))
        self.padding = int(self.json_info.get("Padding", 0) or 0)
        self.score_threshold = float(self.json_info.get("score_threshold", 0.50))
        self.min_size_m = float(self.json_info.get("min_size_m", 0.0))
        self.max_size_m = float(self.json_info.get("max_size_m", 0.0))
        params = self.json_info.get("ModelParameters") or {}
        self.mode = str(params.get("mode") or (self.json_info.get("BraeinAI") or {}).get("Mode") or "binary").lower()

        model_file = self.json_info.get("ModelFile", "")
        if not os.path.isabs(model_file) and is_file:
            model_file = os.path.join(os.path.dirname(os.path.abspath(model_arg)), model_file)

        self.model = torch.jit.load(model_file, map_location=self.device)
        self.model.eval()

    def getParameterInfo(self, *args):
        required = [
            {"name": "raster", "dataType": "raster", "required": True, "displayName": "Raster", "description": "Input Raster"},
            {"name": "model", "dataType": "string", "required": True, "displayName": "Input Model Definition (EMD) File", "description": "EMD JSON file"},
            {"name": "device", "dataType": "numeric", "required": False, "displayName": "Device ID", "description": "Device ID"},
            {"name": "confidence_threshold", "dataType": "numeric", "required": False, "value": self.score_threshold, "displayName": "Confidence Threshold", "description": "Probability threshold (0.0 - 1.0, default 0.50)"},
            {"name": "min_size", "dataType": "numeric", "required": False, "value": self.min_size_m, "displayName": "Min Feature Size (m)", "description": "Minimum size in meters (0 = disabled)"},
            {"name": "max_size", "dataType": "numeric", "required": False, "value": self.max_size_m, "displayName": "Max Feature Size (m)", "description": "Maximum size in meters (0 = disabled)"},
        ]
        if args:
            return args[0] + required[2:]
        return required

    def getConfiguration(self, **scalars):
        if "confidence_threshold" in scalars:
            self.score_threshold = float(scalars["confidence_threshold"])
        elif "threshold" in scalars:
            self.score_threshold = float(scalars["threshold"])
        if "min_size" in scalars:
            self.min_size_m = float(scalars["min_size"])
        if "max_size" in scalars:
            self.max_size_m = float(scalars["max_size"])
        if "padding" in scalars:
            self.padding = max(0, int(scalars["padding"]))
        if "tile_size" in scalars:
            self.block_tile = max(self.tytx, int(scalars["tile_size"]))
        elif "tx" in scalars:
            self.block_tile = max(self.tytx, int(scalars["tx"]))

        return {
            "extractBands": self.json_info.get("ExtractBands", [0, 1, 2]),
            "padding": self.padding,
            "batch_size": 1,
            "tx": self.block_tile,
            "ty": self.block_tile,
            "fixedTileSize": 0,
            "inheritProperties": 2 | 4 | 8,
            "inputMask": True,
        }

    def getFields(self):
        return json.dumps(_FIELDS)

    def getGeometryType(self):
        return GeometryType.Polygon

    def _to_unit_rgb(self, img_chw):
        raw = np.nan_to_num(img_chw[:3].astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if np.issubdtype(img_chw.dtype, np.floating) and float(np.max(raw)) <= 1.0:
            return np.clip(raw, 0.0, 1.0)
        return np.clip(raw / 255.0, 0.0, 1.0)

    def _run_tiled_inference(self, img_chw):
        """Run fixed-shape TorchScript inference over arbitrary (C, H, W) uint8/float image."""
        import torch

        _, H, W = img_chw.shape
        ts = int(self.tytx)
        rgb = self._to_unit_rgb(img_chw)
        if rgb.shape[0] < 3:
            rgb = np.repeat(rgb[:1], 3, axis=0)

        if self.mode != "binary":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
            rgb = (rgb - mean) / std

        stride = max(1, int(ts * 0.8))
        ys = list(range(0, max(H - ts, 0) + 1, stride)) or [0]
        xs = list(range(0, max(W - ts, 0) + 1, stride)) or [0]
        if H > ts and ys[-1] != H - ts:
            ys.append(H - ts)
        if W > ts and xs[-1] != W - ts:
            xs.append(W - ts)

        mc_sum = None
        prob_sum = np.zeros((H, W), dtype=np.float32)
        weight = np.zeros((H, W), dtype=np.float32)

        windows = []
        for y in ys:
            for x in xs:
                x2, y2 = min(x + ts, W), min(y + ts, H)
                tw, th = x2 - x, y2 - y
                patch = rgb[:, y:y2, x:x2]
                if th != ts or tw != ts:
                    patch = np.pad(patch, ((0, 0), (0, ts - th), (0, ts - tw)), mode="edge")
                windows.append((x, y, x2, y2, tw, th, patch))

        infer_bs = 8 if (self.device is not None and self.device.type == "cuda") else 2

        def _forward_batch(batch_items):
            arr = np.stack([w[6] for w in batch_items], axis=0)
            inp = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
            out = self.model(inp)
            return out[0] if isinstance(out, (tuple, list)) else out

        with torch.inference_mode():
            idx = 0
            while idx < len(windows):
                chunk = windows[idx:idx + infer_bs]
                try:
                    out = _forward_batch(chunk)
                except RuntimeError:
                    infer_bs = 1
                    chunk = windows[idx:idx + 1]
                    out = _forward_batch(chunk)

                if self.mode != "binary" and out.ndim == 4 and out.shape[1] > 2:
                    c_out = int(out.shape[1])
                    if mc_sum is None:
                        mc_sum = np.zeros((c_out, H, W), dtype=np.float32)
                    tp_batch = torch.softmax(out, dim=1).float().cpu().numpy()
                    for b_i, (x, y, x2, y2, tw, th, _) in enumerate(chunk):
                        mc_sum[:, y:y2, x:x2] += tp_batch[b_i, :, :th, :tw]
                        weight[y:y2, x:x2] += 1.0
                else:
                    if out.ndim == 4 and out.shape[1] > 1:
                        tp_batch = torch.softmax(out, dim=1)[:, 1].float().cpu().numpy()
                    else:
                        tp_batch = torch.sigmoid(out)[:, 0].float().cpu().numpy()
                    for b_i, (x, y, x2, y2, tw, th, _) in enumerate(chunk):
                        prob_sum[y:y2, x:x2] += tp_batch[b_i, :th, :tw]
                        weight[y:y2, x:x2] += 1.0
                idx += len(chunk)

        if mc_sum is not None:
            probs = mc_sum / np.maximum(weight[None, :, :], 1e-6)
            return probs, None
        return None, prob_sum / np.maximum(weight, 1e-6)

    def _fg_classes(self):
        classes = self.json_info.get("Classes") or []
        return [
            c for c in classes
            if isinstance(c, dict) and str(c.get("Name", "")).strip().lower() not in ("background", "nodata", "no_data", "default", "unknown")
        ]

    def updatePixels(self, tlc, shape, props, **pixelBlocks):
        raster_pixels = pixelBlocks["raster_pixels"]
        mc_probs, bin_prob = self._run_tiled_inference(raster_pixels)
        if mc_probs is not None:
            cls_map = np.argmax(mc_probs, axis=0).astype(np.int32)
        else:
            fg = self._fg_classes()
            fg_val = int(fg[0].get("Value", 1)) if fg else 1
            cls_map = np.where(bin_prob >= self.score_threshold, fg_val, 0).astype(np.int32)
        if self.padding > 0 and cls_map.shape[0] > 2 * self.padding and cls_map.shape[1] > 2 * self.padding:
            cls_map = cls_map[self.padding:-self.padding, self.padding:-self.padding]
        return cls_map[None, :, :]

    def vectorize(self, **pixelBlocks):
        raster_mask = pixelBlocks.get("raster_mask")
        raster_pixels = pixelBlocks["raster_pixels"].copy()
        if raster_mask is not None:
            raster_pixels[np.where(raster_mask == 0)] = 0

        empty = {"displayFieldName": "", "fields": [], "features": []}
        if float(np.std(self._to_unit_rgb(raster_pixels))) < 0.005:
            return {"output_vectors": json.dumps(empty)}

        mc_probs, bin_prob = self._run_tiled_inference(raster_pixels)
        pad = self.padding if (self.padding > 0 and raster_pixels.shape[1] > 2 * self.padding and raster_pixels.shape[2] > 2 * self.padding) else 0

        pixel_size = pixelBlocks.get("pixel_size")
        m_per_px = ((abs(float(pixel_size[0])) + abs(float(pixel_size[1]))) / 2.0) if (pixel_size is not None and len(pixel_size) >= 2 and pixel_size[0] > 0) else 0.50

        fg = self._fg_classes()
        default_cls = str(fg[0].get("Name", "road")) if fg else "road"

        features = {
            "displayFieldName": "",
            "fieldAliases": {"FID": "FID", "Class": "Class", "Confidence": "Confidence"},
            "geometryType": "esriGeometryPolygon",
            "fields": [
                {"name": "FID", "type": "esriFieldTypeOID", "alias": "FID"},
                {"name": "Class", "type": "esriFieldTypeString", "alias": "Class"},
                {"name": "Confidence", "type": "esriFieldTypeDouble", "alias": "Confidence"},
            ],
            "features": [],
        }

        oid = 1
        if mc_probs is not None:
            if pad > 0:
                mc_probs = mc_probs[:, pad:-pad, pad:-pad]
            cls_map = np.argmax(mc_probs, axis=0)
            max_p = np.max(mc_probs, axis=0)
            for cid in range(1, mc_probs.shape[0]):
                mask_u8 = ((cls_map == cid) & (max_p >= self.score_threshold)).astype(np.uint8)
                if not np.any(mask_u8):
                    continue
                cname = next((str(c.get("Name")) for c in self.json_info.get("Classes", []) if c.get("Value") == cid), f"class_{cid}")
                for rings, comp_mask in _extract_polygon_rings(mask_u8, epsilon=1.2, min_area=8.0):
                    xs = [p[0] for p in rings[0]]
                    ys = [p[1] for p in rings[0]]
                    w_m = (max(xs) - min(xs)) * m_per_px
                    h_m = (max(ys) - min(ys)) * m_per_px
                    if self.min_size_m > 0 and max(w_m, h_m) < self.min_size_m:
                        continue
                    if self.max_size_m > 0 and (w_m > self.max_size_m or h_m > self.max_size_m):
                        continue
                    conf = float(np.mean(mc_probs[cid][comp_mask])) if comp_mask is not None else float(self.score_threshold)
                    features["features"].append({
                        "attributes": {"OID": oid, "Class": cname, "Confidence": round(conf, 4)},
                        "geometry": {"rings": rings},
                    })
                    oid += 1
        else:
            if pad > 0:
                bin_prob = bin_prob[pad:-pad, pad:-pad]
            mask_u8 = (bin_prob >= self.score_threshold).astype(np.uint8)
            if np.any(mask_u8):
                for rings, comp_mask in _extract_polygon_rings(mask_u8, epsilon=1.2, min_area=8.0):
                    xs = [p[0] for p in rings[0]]
                    ys = [p[1] for p in rings[0]]
                    w_m = (max(xs) - min(xs)) * m_per_px
                    h_m = (max(ys) - min(ys)) * m_per_px
                    if self.min_size_m > 0 and max(w_m, h_m) < self.min_size_m:
                        continue
                    if self.max_size_m > 0 and (w_m > self.max_size_m or h_m > self.max_size_m):
                        continue
                    conf = float(np.mean(bin_prob[comp_mask])) if comp_mask is not None else float(self.score_threshold)
                    features["features"].append({
                        "attributes": {"OID": oid, "Class": default_cls, "Confidence": round(conf, 4)},
                        "geometry": {"rings": rings},
                    })
                    oid += 1

        return {"output_vectors": json.dumps(features)}


class BraeinAIImageClassifier(BraeinAISegmentationDetector):
    """Alias for ArcGIS Pro Classify Pixels Using Deep Learning."""

