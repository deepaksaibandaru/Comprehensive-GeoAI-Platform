"""
BraeinAIObjectDetector.py - Self-contained Faster R-CNN / R-CNN Python Raster
Function for ArcGIS Pro (`Detect Objects Using Deep Learning`).

Supports torchvision Faster R-CNN backbones (`resnet50`, `resnet18`, `resnet34`,
`resnet101`, `mobilenet_v2`) without relying on `arcgis.learn`.
"""

import json
import os
import re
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


def _esri_to_torchvision_key(k):
    k = re.sub(r"(backbone\.fpn\.inner_blocks\.\d+)\.(weight|bias)", r"\1.0.\2", k)
    k = re.sub(r"(backbone\.fpn\.layer_blocks\.\d+)\.(weight|bias)", r"\1.0.\2", k)
    k = re.sub(r"rpn\.head\.conv\.(weight|bias)", r"rpn.head.conv.0.0.\1", k)
    return k


def _build_fasterrcnn(backbone_name, num_classes, min_size, max_size):
    import torchvision
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone, mobilenet_backbone
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    b = str(backbone_name or "resnet50").lower().strip()
    if b in ("resnet18", "resnet34", "resnet101"):
        bb = resnet_fpn_backbone(backbone_name=b, weights=None, trainable_layers=5)
        return FasterRCNN(bb, num_classes=num_classes, min_size=min_size, max_size=max_size)
    if b == "mobilenet_v2":
        bb = mobilenet_backbone("mobilenet_v2", weights=None, fpn=True)
        return FasterRCNN(bb, num_classes=num_classes, min_size=min_size, max_size=max_size)

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


class BraeinAIObjectDetector:
    def __init__(self):
        self.name = "Object Detection"
        self.description = "Braein.ai Faster R-CNN / R-CNN object detector."
        self.model = None
        self.json_info = None
        self.device = None
        self.score_threshold = 0.50
        self.padding = 56
        self.tytx = 256
        self.min_size_m = 0.0
        self.max_size_m = 0.0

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
        self.padding = int(self.json_info.get("Padding", 56) or 0)
        self.score_threshold = float(self.json_info.get("score_threshold", 0.50))
        self.min_size_m = float(self.json_info.get("min_size_m", 0.0))
        self.max_size_m = float(self.json_info.get("max_size_m", 0.0))

        model_file = self.json_info.get("ModelFile", "")
        if not os.path.isabs(model_file) and is_file:
            model_file = os.path.join(os.path.dirname(os.path.abspath(model_arg)), model_file)

        if str(model_file).lower().endswith(".torchscript.pt"):
            self.model = torch.jit.load(model_file, map_location=self.device)
            self.model.eval()
            return

        classes = self.json_info.get("Classes") or []
        num_classes = len(classes) + 1
        params = self.json_info.get("ModelParameters") or {}
        backbone = params.get("backbone", "resnet50")

        raw_sd = torch.load(model_file, map_location="cpu", weights_only=True)
        if isinstance(raw_sd, dict) and "model_state_dict" in raw_sd:
            raw_sd = raw_sd["model_state_dict"]

        if any("box_predictor.cls_score.weight" in k for k in raw_sd):
            k_cls = next(k for k in raw_sd if k.endswith("box_predictor.cls_score.weight"))
            num_classes = int(raw_sd[k_cls].shape[0])

        self.model = _build_fasterrcnn(backbone, num_classes, self.tytx, max(self.tytx * 2, 1024))
        tv_sd = {_esri_to_torchvision_key(k): v for k, v in raw_sd.items()}
        self.model.load_state_dict(tv_sd, strict=False)
        self.model.to(self.device)
        self.model.eval()

    def getParameterInfo(self, *args):
        required = [
            {"name": "raster", "dataType": "raster", "required": True, "displayName": "Raster", "description": "Input Raster"},
            {"name": "model", "dataType": "string", "required": True, "displayName": "Input Model Definition (EMD) File", "description": "EMD JSON file"},
            {"name": "device", "dataType": "numeric", "required": False, "displayName": "Device ID", "description": "Device ID"},
            {"name": "confidence_threshold", "dataType": "numeric", "required": False, "value": self.score_threshold, "displayName": "Confidence Threshold", "description": "Score threshold (0.0 - 1.0)"},
            {"name": "min_size", "dataType": "numeric", "required": False, "value": self.min_size_m, "displayName": "Min Size (m)", "description": "Minimum object size in meters (0 = disabled)"},
            {"name": "max_size", "dataType": "numeric", "required": False, "value": self.max_size_m, "displayName": "Max Size (m)", "description": "Maximum object size in meters (0 = disabled)"},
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
            self.tytx = int(scalars["tile_size"])
        elif "tx" in scalars:
            self.tytx = int(scalars["tx"])

        return {
            "extractBands": self.json_info.get("ExtractBands", [0, 1, 2]),
            "padding": self.padding,
            "batch_size": 1,
            "tx": self.tytx,
            "ty": self.tytx,
            "fixedTileSize": 0,
            "inheritProperties": 2 | 4 | 8,
            "inputMask": True,
        }

    def getFields(self):
        return json.dumps(_FIELDS)

    def getGeometryType(self):
        return GeometryType.Polygon

    def vectorize(self, **pixelBlocks):
        import torch

        raster_mask = pixelBlocks.get("raster_mask")
        raster_pixels = pixelBlocks["raster_pixels"].copy()
        if raster_mask is not None:
            raster_pixels[np.where(raster_mask == 0)] = 0

        raw = np.nan_to_num(raster_pixels[:3].astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if np.issubdtype(raster_pixels.dtype, np.floating) and float(np.max(raw)) <= 1.0:
            img_f = np.clip(raw, 0.0, 1.0)
        else:
            img_f = np.clip(raw / 255.0, 0.0, 1.0)

        empty = {"displayFieldName": "", "fields": [], "features": []}
        if float(np.std(img_f)) < 0.005:
            return {"output_vectors": json.dumps(empty)}

        chip_h, chip_w = img_f.shape[1], img_f.shape[2]
        pixel_size = pixelBlocks.get("pixel_size")
        m_per_px = ((abs(float(pixel_size[0])) + abs(float(pixel_size[1]))) / 2.0) if (pixel_size is not None and len(pixel_size) >= 2 and pixel_size[0] > 0) else 0.50

        if hasattr(self.model, "transform"):
            self.model.transform.min_size = (min(chip_h, chip_w),)
            self.model.transform.max_size = max(chip_h, chip_w, 1024)

        inp = torch.from_numpy(np.ascontiguousarray(img_f)).to(self.device)
        with torch.inference_mode():
            outputs = self.model([inp])
        out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        boxes = out["boxes"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()

        classes = self.json_info.get("Classes") or []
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
        for i in range(len(scores)):
            s = float(scores[i])
            if s < self.score_threshold:
                continue
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < 4:
                continue
            w_m, h_m = bw * m_per_px, bh * m_per_px
            if self.min_size_m > 0 and (w_m < self.min_size_m or h_m < self.min_size_m):
                continue
            if self.max_size_m > 0 and (w_m > self.max_size_m or h_m > self.max_size_m):
                continue

            if self.padding > 0 and chip_w > 2 * self.padding and chip_h > 2 * self.padding:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                if cx < self.padding or cx >= (chip_w - self.padding) or cy < self.padding or cy >= (chip_h - self.padding):
                    continue
                x1 -= self.padding; x2 -= self.padding
                y1 -= self.padding; y2 -= self.padding

            lbl = int(labels[i]) - 1
            cls_name = classes[lbl].get("Name", str(labels[i])) if (0 <= lbl < len(classes)) else "object"
            ring = [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
            features["features"].append({
                "attributes": {"OID": oid, "Class": cls_name, "Confidence": round(s, 4)},
                "geometry": {"rings": [ring]},
            })
            oid += 1

        return {"output_vectors": json.dumps(features)}
