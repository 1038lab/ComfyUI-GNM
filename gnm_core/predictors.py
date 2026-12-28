from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import json
import math
import os
from pathlib import Path
import sys
import threading
from typing import Any

import cv2
import numpy as np
from scipy.spatial import transform as scipy_transform

from .models import ensure_asset

_OPENCV_MAX_SIZE = int(np.iinfo(np.short).max)
_PRESCALE_FACTOR = 2.0
_SIGMA_FLOOR = 1e-3
_MIN_LANDMARKS_FOR_BOX = 2
_MIN_BOX_SIZE = 1.0
_MAX_UPSCALE = 8


def default_cpu_threads() -> int:
    return max(2, min(16, os.cpu_count() or 4))


def _border_mode(padding_mode: str) -> int:
    m = (padding_mode or "").strip().lower()
    if m in ("", "replicate"):
        return cv2.BORDER_REPLICATE
    if m == "constant":
        return cv2.BORDER_CONSTANT
    if m == "reflect":
        return cv2.BORDER_REFLECT
    raise ValueError(f"Unsupported padding mode: {padding_mode!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Rectangle:
    top_left: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    size: np.ndarray = dataclasses.field(default_factory=lambda: np.ones(2, dtype=np.float32))

    def __post_init__(self) -> None:
        tl = np.asarray(self.top_left, dtype=np.float32)
        sz = np.asarray(self.size, dtype=np.float32)
        object.__setattr__(self, "top_left", tl)
        object.__setattr__(self, "size", sz)

    @property
    def width(self) -> float:
        return float(self.size[0])

    @property
    def height(self) -> float:
        return float(self.size[1])

    @property
    def center(self) -> np.ndarray:
        return self.top_left + self.size / 2.0

    @property
    def bottom_right(self) -> np.ndarray:
        return self.top_left + self.size

    @property
    def xyxy(self) -> np.ndarray:
        return np.concatenate([self.top_left, self.bottom_right], axis=0).astype(np.float32)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    def intersection(self, other: "Rectangle") -> "Rectangle":
        tl = np.maximum(self.top_left, other.top_left)
        br = np.minimum(self.bottom_right, other.bottom_right)
        return Rectangle(top_left=tl, size=np.maximum(br - tl, 0.0))

    def iou(self, other: "Rectangle") -> float:
        if self.is_empty or other.is_empty:
            return 0.0
        inter = self.intersection(other).area
        union = self.area + other.area - inter
        return 0.0 if union <= 0.0 else float(inter / union)

    def expand(self, factor: float) -> "Rectangle":
        ns = self.size * (1.0 + factor)
        return Rectangle(top_left=self.center - ns / 2.0, size=ns)

    def set_aspect_ratio(self, aspect_ratio: float) -> "Rectangle":
        h1 = self.width / aspect_ratio
        w2 = self.height * aspect_ratio
        if w2 * self.height < self.width * h1:
            ns = np.array([self.width, h1], dtype=np.float32)
        else:
            ns = np.array([w2, self.height], dtype=np.float32)
        return Rectangle(top_left=self.center - ns / 2.0, size=ns)

    def get_affine_transform_to(self, other: "Rectangle") -> np.ndarray:
        scale = other.size / self.size
        delta = -self.top_left * scale + other.top_left
        return np.hstack([np.diag(scale), delta[:, np.newaxis]])

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.all(points >= self.top_left, axis=-1) & np.all(points <= self.bottom_right, axis=-1)

    @classmethod
    def from_points(cls, points: np.ndarray) -> "Rectangle":
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0))

    @classmethod
    def from_image(cls, image: np.ndarray) -> "Rectangle":
        h, w = image.shape[:2]
        return cls(top_left=np.zeros(2, dtype=np.float32), size=(w, h))


@dataclasses.dataclass(frozen=True, kw_only=True)
class BoundingBox(Rectangle):
    confidence: float = 1.0

    @classmethod
    def from_points(cls, points: np.ndarray, confidence: float = 1.0) -> "BoundingBox":  # type: ignore[override]
        return cls(top_left=np.min(points, axis=0), size=np.ptp(points, axis=0), confidence=float(confidence))


@dataclasses.dataclass(frozen=True, kw_only=True)
class ROI:
    source_rectangle: Rectangle
    destination_rectangle: Rectangle

    @property
    def destination_size(self) -> tuple[int, int]:
        return (int(self.destination_rectangle.width), int(self.destination_rectangle.height))

    @property
    def source_to_roi_transform(self) -> np.ndarray:
        return self.source_rectangle.get_affine_transform_to(self.destination_rectangle)

    @property
    def roi_to_source_transform(self) -> np.ndarray:
        return self.destination_rectangle.get_affine_transform_to(self.source_rectangle)

    @property
    def roi_scale(self) -> float:
        return float(np.mean(self.destination_rectangle.size / self.source_rectangle.size))

    @property
    def is_source_empty(self) -> bool:
        return self.source_rectangle.is_empty

    def will_trigger_opencv_error(self, hw: tuple[int, int]) -> bool:
        dw, dh = self.destination_rectangle.size
        if dh >= _OPENCV_MAX_SIZE or dw >= _OPENCV_MAX_SIZE:
            return True
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            sh, sw = int(round(scale * hw[0])), int(round(scale * hw[1]))
            return sh <= 0 or sw <= 0 or sh >= _OPENCV_MAX_SIZE or sw >= _OPENCV_MAX_SIZE
        return hw[0] >= _OPENCV_MAX_SIZE or hw[1] >= _OPENCV_MAX_SIZE

    def validate(self) -> None:
        if (
            not np.all(np.isfinite(self.source_rectangle.top_left))
            or not np.all(np.isfinite(self.source_rectangle.size))
            or self.source_rectangle.is_empty
            or self.destination_rectangle.is_empty
            or self.destination_size[0] < 1
            or self.destination_size[1] < 1
        ):
            raise ValueError("Invalid or empty ROI.")

    def extract_image(self, source_image: np.ndarray, border_mode: int = cv2.BORDER_REPLICATE) -> np.ndarray:
        if self.will_trigger_opencv_error(source_image.shape[:2]):
            raise ValueError("Image or ROI size exceeds OpenCV warpAffine limits.")
        tf = self.source_to_roi_transform
        scale = self.roi_scale * _PRESCALE_FACTOR
        if scale < 1.0:
            src = cv2.resize(source_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            tf = tf @ np.diag([1.0 / scale, 1.0 / scale, 1.0])
        else:
            src = source_image
        return cv2.warpAffine(src, tf, self.destination_size, flags=cv2.INTER_LINEAR, borderMode=border_mode)

    @classmethod
    def from_box(cls, box: Rectangle, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        rw, rh = roi_size
        src = box.set_aspect_ratio(rw / rh).expand(expansion_factor)
        return cls(source_rectangle=src, destination_rectangle=Rectangle(size=(rw, rh)))

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        roi_size: tuple[int, int],
        expansion_factor: float = 0.0,
        *,
        image_size: tuple[int, int] | None = None,
        weights: np.ndarray | None = None,
        clip_to_image: bool | None = None,
    ) -> "ROI":
        if clip_to_image is None:
            clip_to_image = image_size is not None
        pts = np.asarray(points, dtype=np.float32)
        valid = np.all(np.isfinite(pts), axis=-1)
        if weights is not None:
            w = np.asarray(weights, dtype=np.float32)
            valid = valid & np.isfinite(w) & (w > 0.0)
        if not np.any(valid):
            raise ValueError("No valid points to compute ROI.")
        pts = pts[valid]
        if clip_to_image and image_size is not None:
            pts = np.clip(pts, (0.0, 0.0), (float(image_size[0]), float(image_size[1])))
        box = Rectangle.from_points(pts)
        if box.is_empty:
            raise ValueError("Degenerate zero-area ROI box.")
        return cls.from_box(box, roi_size, expansion_factor)

    @classmethod
    def from_image(cls, image: np.ndarray, roi_size: tuple[int, int], expansion_factor: float = 0.0) -> "ROI":
        return cls.from_box(Rectangle.from_image(image), roi_size, expansion_factor)


def crop_intrinsics(camera_to_image: np.ndarray, rois: Sequence[ROI]) -> np.ndarray:
    k = np.asarray(camera_to_image, dtype=np.float32)
    s2r = np.stack([np.vstack([roi.source_to_roi_transform, [0.0, 0.0, 1.0]]) for roi in rois], axis=0)
    return np.asarray(s2r @ k, dtype=np.float32)


class TFLiteRunner:
    def __init__(
        self,
        model_path: str | Path,
        num_threads: int | None = None,
        device: Any | None = None,
        signatures: tuple[str, ...] | None = None,
    ):
        self._lock = threading.Lock()
        self._closed = False
        self._torch_runner = None
        self._interp = None
        self._runners: dict[str, Any] = {}

        if device is not None:
            import torch

            dev = torch.device(device)
            if dev.type != "cpu":
                from .tflite_torch import TorchTFLiteRunner

                self._torch_runner = TorchTFLiteRunner(model_path, device=dev, signatures=signatures)
                self.input_specs = self._torch_runner.input_specs
                return

        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as e:
            raise RuntimeError(
                f"ai-edge-litert is required for GNM predictors. Install via: {sys.executable} -m pip install ai-edge-litert"
            ) from e

        threads = int(num_threads) if num_threads else default_cpu_threads()
        self._interp = Interpreter(model_path=str(model_path), num_threads=threads)
        self._sig_list = self._interp.get_signature_list()
        self._runners = {sig: self._interp.get_signature_runner(sig) for sig in self._sig_list}
        self.input_specs: dict[str, dict[str, tuple[tuple[int | None, ...], np.dtype]]] = {}
        for sig, runner in self._runners.items():
            specs = {}
            for name, d in runner.get_input_details().items():
                raw = d.get("shape_signature", d["shape"])
                shape = tuple(None if int(x) == -1 else int(x) for x in raw)
                specs[name] = (shape, np.dtype(d["dtype"]))
            self.input_specs[sig] = specs

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._torch_runner is not None:
                self._torch_runner.close()
                self._torch_runner = None
            self._runners.clear()
            self._interp = None

    def __call__(self, inputs: Mapping[str, np.ndarray], *, signature: str) -> dict[str, np.ndarray]:
        runner = self._torch_runner
        if runner is not None:
            return runner(inputs, signature=signature)
        in_specs = self.input_specs[signature]
        arrays = {name: np.ascontiguousarray(inputs[name], dtype=dt) for name, (_, dt) in in_specs.items()}
        with self._lock:
            if self._closed or self._interp is None:
                raise RuntimeError("TFLiteRunner is closed.")
            raw = self._runners[signature](**arrays)
            return {k: np.array(v, copy=True) for k, v in raw.items()}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Dense2DLandmarks:
    coordinates: np.ndarray
    sigmas: np.ndarray | None = None
    rois: Sequence[ROI] | None = None

    @functools.cached_property
    def normalized_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        roi_sizes = np.asarray([roi.destination_rectangle.size for roi in self.rois], dtype=np.float32)
        scale = roi_sizes[:, np.newaxis, :] if self.sigmas.shape[-1] == 2 else np.mean(roi_sizes, axis=-1)[:, np.newaxis, np.newaxis]
        return np.asarray(self.sigmas / scale, dtype=np.float32)

    @functools.cached_property
    def image_coordinates(self) -> np.ndarray:
        assert self.rois is not None
        tf = np.asarray([roi.roi_to_source_transform for roi in self.rois], dtype=np.float32)
        return np.asarray(np.einsum("bij,bnj->bni", tf[..., :2], self.coordinates) + tf[:, np.newaxis, :, 2], dtype=np.float32)

    @functools.cached_property
    def image_sigmas(self) -> np.ndarray | None:
        if self.sigmas is None or self.rois is None:
            return None
        scales = np.array([roi.roi_scale for roi in self.rois], dtype=np.float32)
        return np.asarray(self.sigmas / scales[:, np.newaxis, np.newaxis], dtype=np.float32)


def _pad_batch_axis(arr: np.ndarray, target_b: int) -> np.ndarray:
    pad = target_b - arr.shape[0]
    return arr if pad <= 0 else np.concatenate([arr, np.repeat(arr[-1:], pad, axis=0)], axis=0)


class LandmarkModel:
    def __init__(self, model_dir: str | Path, num_threads: int | None = None, device: Any | None = None):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.signature = self.metadata.get("default_signature", "serving_default")
        sig_entry = next(s for s in self.metadata["signatures"] if s["signature_name"] == self.signature)
        task = next(t["landmarks"] for t in sig_entry["tasks"] if "landmarks" in t)
        self.image_key: str = task.get("image_key") or "image"
        self.coordinates_key: str = task["coordinates_key"]
        self.variances_key: str = task["variances_key"]
        self.landmark_indices = np.asarray(task.get("landmark_indices", []), dtype=np.int32)
        conn_raw = task.get("connectivity", [])
        self.connectivity = np.asarray([[c["first"], c["second"]] for c in conn_raw], dtype=np.int32) if conn_raw else None

        roi_info = self.metadata["roi_info"]
        self.roi_size = (int(roi_info["roi_size"]["width"]), int(roi_info["roi_size"]["height"]))
        self.roi_expansion_factor = float(roi_info.get("expansion_factor", 0.0))
        self.crop_to_image = bool(roi_info.get("crop_to_image", False))
        self.border_mode = _border_mode(roi_info.get("padding_mode", ""))

        self.runner = TFLiteRunner(model_dir / "model.tflite", num_threads=num_threads, device=device, signatures=(self.signature,))
        img_shape = self.runner.input_specs[self.signature][self.image_key][0]
        self.batch_size: int | None = img_shape[0] if img_shape else None

    @classmethod
    def load(
        cls,
        preset: str = "small",
        models_root: str | Path | None = None,
        num_threads: int | None = None,
        device: Any | None = None,
    ) -> "LandmarkModel":
        key = "glr_large" if preset == "large" else "glr_small"
        return cls(ensure_asset(key, models_root), num_threads=num_threads, device=device)

    def close(self) -> None:
        self.runner.close()

    def roi_from_box(self, box: Rectangle) -> ROI:
        return ROI.from_box(box, self.roi_size, self.roi_expansion_factor)

    def roi_from_points(self, points: np.ndarray, *, image_size: tuple[int, int] | None = None, clip_to_image: bool | None = None) -> ROI:
        return ROI.from_points(points, self.roi_size, self.roi_expansion_factor, image_size=image_size, clip_to_image=clip_to_image)

    def _run_raw(self, images_roi: np.ndarray, batch_size: int | None = None) -> dict[str, np.ndarray]:
        n = images_roi.shape[0]
        bs = self.batch_size if self.batch_size is not None else (batch_size or 16)
        chunks = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            clen = e - s
            chunk = images_roi[s:e]
            if self.batch_size is not None and clen < self.batch_size:
                out = self.runner({self.image_key: _pad_batch_axis(chunk, self.batch_size)}, signature=self.signature)
                out = {k: v[:clen] for k, v in out.items()}
            else:
                out = self.runner({self.image_key: chunk}, signature=self.signature)
            chunks.append(out)
        return chunks[0] if len(chunks) == 1 else {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

    def predict_from_rois(self, images: Sequence[np.ndarray], rois: Sequence[ROI], *, batch_size: int | None = None, refinement_steps: int = 0) -> Dense2DLandmarks:
        cur_rois = list(rois)
        crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
        raw = self._run_raw(crops, batch_size=batch_size)
        preds = self._decode(raw, cur_rois)
        for _ in range(refinement_steps):
            new_rois = []
            for img, fc, prev_roi in zip(images, preds.image_coordinates, cur_rois):
                h, w = img.shape[:2]
                try:
                    new_rois.append(self.roi_from_points(fc, image_size=(w, h), clip_to_image=self.crop_to_image))
                except ValueError:
                    new_rois.append(prev_roi)
            cur_rois = new_rois
            crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(cur_rois, images)], axis=0)
            preds = self._decode(self._run_raw(crops, batch_size=batch_size), cur_rois)
        return preds

    def predict_from_image(self, image: np.ndarray, *, roi: ROI | None = None, refinement_steps: int | None = None) -> Dense2DLandmarks:
        if refinement_steps is None:
            refinement_steps = 0 if roi is not None else 2
        if roi is None:
            roi = ROI.from_image(image, self.roi_size, self.roi_expansion_factor)
        return self.predict_from_rois([image], [roi], refinement_steps=refinement_steps)

    def _decode(self, raw: Mapping[str, np.ndarray], rois: Sequence[ROI]) -> Dense2DLandmarks:
        coords = np.asarray(raw[self.coordinates_key], dtype=np.float32)
        variances = np.asarray(raw[self.variances_key], dtype=np.float32)
        sigmas = np.sqrt(np.maximum(variances, np.float32(0.0)))
        if sigmas.ndim == 2:
            sigmas = sigmas[..., np.newaxis]
        return Dense2DLandmarks(coordinates=coords, sigmas=sigmas, rois=tuple(rois))


@dataclasses.dataclass(frozen=True, kw_only=True)
class GMRPrediction:
    identity: np.ndarray
    expression: np.ndarray
    rotations: np.ndarray
    translation: np.ndarray


class GMRModel:
    def __init__(
        self,
        model_dir: str | Path,
        signature: str = "inference_with_camera_to_image",
        num_threads: int | None = None,
        device: Any | None = None,
    ):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.signature = signature
        sig_entry = next(s for s in self.metadata["signatures"] if s["signature_name"] == self.signature)
        task = next(t["gmr"] for t in sig_entry["tasks"] if "gmr" in t)
        self.required_arguments = tuple(sig_entry.get("required_arguments", []))
        self.image_key: str = task.get("image_key") or "color_image"
        self.identity_key: str = task["identity_key"]
        self.expression_key: str = task["expression_key"]
        self.rotations_key: str = task["rotations_key"]
        self.translation_key: str = task["translation_key"]
        self.rotation_representation: str = task.get("rotation_representation", "ROTMATS")

        roi_info = self.metadata["roi_info"]
        self.roi_size = (int(roi_info["roi_size"]["width"]), int(roi_info["roi_size"]["height"]))
        self.roi_expansion_factor = float(roi_info.get("expansion_factor", 0.0))
        self.border_mode = _border_mode(roi_info.get("padding_mode", ""))

        self.runner = TFLiteRunner(model_dir / "model.tflite", num_threads=num_threads, device=device, signatures=(self.signature,))
        img_shape = self.runner.input_specs[self.signature][self.image_key][0]
        self.batch_size: int | None = img_shape[0] if img_shape else None

    @classmethod
    def load(
        cls,
        models_root: str | Path | None = None,
        num_threads: int | None = None,
        device: Any | None = None,
    ) -> "GMRModel":
        return cls(ensure_asset("gmr_head", models_root), num_threads=num_threads, device=device)

    def close(self) -> None:
        self.runner.close()

    def roi_from_points(self, points: np.ndarray, *, weights: np.ndarray | None = None) -> ROI:
        return ROI.from_points(points, self.roi_size, self.roi_expansion_factor, weights=weights)

    def predict_from_rois(self, images: Sequence[np.ndarray], rois: Sequence[ROI], *, camera_to_image: np.ndarray | None = None, batch_size: int | None = None) -> GMRPrediction:
        crops = np.stack([roi.extract_image(img, border_mode=self.border_mode) for roi, img in zip(rois, images)], axis=0)
        extra: dict[str, np.ndarray] = {}
        if camera_to_image is not None and "camera_to_image" in self.required_arguments:
            extra["camera_to_image"] = np.asarray(camera_to_image, dtype=np.float32)
        if "image_padding" in self.required_arguments:
            extra["image_padding"] = np.ones((*crops.shape[:3], 1), dtype=np.uint8)
        if "is_valid_intrinsics" in self.required_arguments:
            extra["is_valid_intrinsics"] = np.ones((crops.shape[0],), dtype=bool)

        n = crops.shape[0]
        bs = self.batch_size if self.batch_size is not None else (batch_size or 8)
        chunks = []
        for s in range(0, n, bs):
            e = min(n, s + bs)
            clen = e - s
            ci = crops[s:e]
            ce = {k: v[s:e] for k, v in extra.items()}
            if self.batch_size is not None and clen < self.batch_size:
                ci = _pad_batch_axis(ci, self.batch_size)
                ce = {k: _pad_batch_axis(v, self.batch_size) for k, v in ce.items()}
                raw = self.runner({self.image_key: ci, **ce}, signature=self.signature)
                raw = {k: v[:clen] for k, v in raw.items()}
            else:
                raw = self.runner({self.image_key: ci, **ce}, signature=self.signature)
            chunks.append(raw)
        combined = chunks[0] if len(chunks) == 1 else {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

        identity = np.nan_to_num(np.asarray(combined[self.identity_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        expression = np.nan_to_num(np.asarray(combined[self.expression_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_rot = np.nan_to_num(np.asarray(combined[self.rotations_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        translation = np.nan_to_num(np.asarray(combined[self.translation_key], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.rotation_representation == "ROTMATS":
            rotvec = scipy_transform.Rotation.from_matrix(raw_rot.reshape(-1, 3, 3)).as_rotvec()
            rotations = np.asarray(rotvec, dtype=np.float32).reshape(*raw_rot.shape[:-2], 3)
        else:
            rotations = raw_rot
        return GMRPrediction(identity=identity, expression=expression, rotations=rotations, translation=translation)


def extract_tight_box(image_coordinates: np.ndarray, normalized_sigmas: np.ndarray, image_rectangle: Rectangle, crop_to_image: bool) -> BoundingBox | None:
    finite = np.all(np.isfinite(image_coordinates), axis=-1)
    if int(np.count_nonzero(finite)) < _MIN_LANDMARKS_FOR_BOX:
        return None
    valid_coords = image_coordinates[finite]
    valid_sigmas = normalized_sigmas[finite]
    if crop_to_image:
        in_img = image_rectangle.contains(valid_coords)
        if not np.any(in_img):
            return None
        box_pts = np.clip(valid_coords, (0.0, 0.0), (image_rectangle.width, image_rectangle.height))
        scored = valid_sigmas[in_img]
    else:
        box_pts = valid_coords
        scored = valid_sigmas
    if np.any(np.isnan(scored)):
        return None
    conf = 1.0 / (1.0 + float(np.mean(scored, dtype=np.float64)))
    box = BoundingBox.from_points(box_pts, confidence=conf)
    if box.width < _MIN_BOX_SIZE or box.height < _MIN_BOX_SIZE or image_rectangle.intersection(box).is_empty:
        return None
    return box


class IterativeDetector:
    def __init__(self, model: LandmarkModel, max_steps: int = 3, convergence_iou: float = 0.95):
        self.model = model
        self.max_steps = max_steps
        self.convergence_iou = convergence_iou

    def detect(self, image: np.ndarray) -> BoundingBox | None:
        img_rect = Rectangle.from_image(image)
        cur_roi = ROI.from_image(image, self.model.roi_size, 0.0)
        hw = (int(image.shape[0]), int(image.shape[1]))
        prev_box: BoundingBox | None = None
        for _ in range(self.max_steps):
            preds = self.model.predict_from_rois([image], [cur_roi], refinement_steps=0)
            assert preds.normalized_sigmas is not None
            cur_box = extract_tight_box(preds.image_coordinates[0], preds.normalized_sigmas[0], img_rect, self.model.crop_to_image)
            if cur_box is None:
                return None
            next_roi = self.model.roi_from_box(cur_box)
            try:
                next_roi.validate()
            except ValueError:
                return None
            if next_roi.will_trigger_opencv_error(hw):
                return None
            if prev_box is not None and prev_box.iou(cur_box) >= self.convergence_iou:
                return cur_box
            prev_box = cur_box
            cur_roi = next_roi
        return prev_box


def compute_landmark_weights(
    points_2d: np.ndarray,
    image_sigmas: np.ndarray | None,
    width: int,
    height: int,
    *,
    target_scale: float = 25_000.0,
    power: float = 0.25,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(points_2d, dtype=np.float32)
    finite_coords = np.all(np.isfinite(pts), axis=-1)
    if image_sigmas is not None:
        sig = np.asarray(image_sigmas, dtype=np.float32)
        finite_sig = np.all(np.isfinite(sig), axis=-1)
        safe_sig = np.maximum(np.where(np.isfinite(sig), sig, _SIGMA_FLOOR), _SIGMA_FLOOR)
        mean_var = np.mean(np.square(safe_sig), axis=-1)
        valid_raw = finite_coords & finite_sig
        raw_w = np.where(valid_raw, 0.5 / mean_var, 0.0).astype(np.float32)
    else:
        valid_raw = finite_coords
        raw_w = np.where(valid_raw, 1.0, 0.0).astype(np.float32)

    clean_pts = np.where(valid_raw[..., None], pts, 0.0).astype(np.float32)
    in_frame = (
        np.all(np.isfinite(clean_pts), axis=-1)
        & (clean_pts[..., 0] >= 0.0) & (clean_pts[..., 0] < float(width))
        & (clean_pts[..., 1] >= 0.0) & (clean_pts[..., 1] < float(height))
    )
    w = np.where(valid_raw & in_frame, raw_w, 0.0).astype(np.float32)

    tiny = float(np.finfo(np.float32).tiny)
    valid = np.all(np.isfinite(clean_pts), axis=-1) & np.isfinite(w) & (w >= tiny)
    has_valid = np.any(valid, axis=-1)

    safe_min = np.where(valid[..., None], clean_pts, np.inf)
    safe_max = np.where(valid[..., None], clean_pts, -np.inf)
    span = np.where(has_valid[..., None], np.max(safe_max, axis=-2) - np.min(safe_min, axis=-2), 0.0)
    diag_sq = np.sum(np.square(span), axis=-1, keepdims=True)

    sorted_w = np.sort(np.where(valid, w, np.inf), axis=-1)
    cnt = np.sum(valid, axis=-1, keepdims=True)
    lo_w = np.take_along_axis(sorted_w, np.maximum((cnt - 1) // 2, 0), axis=-1)
    hi_w = np.take_along_axis(sorted_w, np.maximum(cnt // 2, 0), axis=-1)
    hv = has_valid[..., None]
    safe_lo = np.where(hv, lo_w, 1.0)
    safe_hi = np.where(hv, hi_w, 1.0)
    log_med = np.log(safe_hi) + np.log(0.5 * (1.0 + safe_lo / safe_hi))

    can_norm = hv & np.isfinite(diag_sq) & (diag_sq > eps)
    active = valid & can_norm
    log_scale = np.float32(math.log(target_scale)) - np.log(np.where(can_norm, diag_sq, 1.0))
    log_norm = np.where(active, log_scale + power * (np.log(np.where(active, w, 1.0)) - np.where(can_norm, log_med, 0.0)), 0.0)
    norm_w = np.where(active, np.exp(log_norm), 0.0).astype(np.float32)
    return clean_pts, norm_w, valid_raw


def draw_landmarks_frame(
    image: np.ndarray,
    coordinates: np.ndarray,
    connectivity: np.ndarray | None = None,
    *,
    landmark_color: tuple[int, int, int] = (0, 255, 0),
    line_color: tuple[int, int, int] | None = None,
    landmark_colors: np.ndarray | None = None,
    circle_radius: float = 1.5,
    line_thickness: float = 1.0,
) -> np.ndarray:
    canvas = image.copy()
    coords = np.asarray(coordinates, dtype=np.float32)
    h, w = canvas.shape[:2]
    upscale = 1
    fracs = [float(v) for v in (line_thickness, circle_radius) if v > 0 and float(v) % 1.0 != 0.0]
    if fracs:
        upscale = min(_MAX_UPSCALE, int(np.max(np.round([np.ceil(v) / v for v in fracs]).astype(np.int32))))
        if upscale > 1:
            canvas = cv2.resize(canvas, (w * upscale, h * upscale))
            coords = coords * upscale
            line_thickness = int(round(line_thickness * upscale))
            circle_radius = int(round(circle_radius * upscale))

    pt_colors = np.full((len(coords), 3), landmark_color, dtype=np.uint8) if landmark_colors is None else np.array(landmark_colors, dtype=np.uint8, copy=True)
    edge_colors = None
    if connectivity is not None and len(connectivity) > 0:
        if line_color is not None:
            edge_colors = np.broadcast_to(np.asarray(line_color, dtype=np.uint8), (len(connectivity), 3)).copy()
        else:
            edge_colors = pt_colors[connectivity].mean(axis=-2).astype(np.uint8)

    ch, cw = canvas.shape[:2]
    within = (coords[:, 0] >= 0) & (coords[:, 0] < cw) & (coords[:, 1] >= 0) & (coords[:, 1] < ch)
    nan_mask = np.any(np.isnan(coords), axis=-1)
    safe_c = np.round(np.where(np.isnan(coords), -1.0, coords)).astype(np.int32)
    r_int = max(1, int(round(circle_radius)))
    lt_int = max(1, int(round(line_thickness)))

    if connectivity is not None and edge_colors is not None:
        for (p0, p1), col, (ok0, ok1), (n0, n1) in zip(safe_c[connectivity], edge_colors, within[connectivity], nan_mask[connectivity]):
            if n0 or n1 or (not ok0 and not ok1):
                continue
            cv2.line(canvas, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), tuple(col.tolist()), lt_int, cv2.LINE_AA)

    for (cx, cy), col, ok in zip(safe_c, pt_colors, within):
        if ok:
            cv2.circle(canvas, (int(cx), int(cy)), radius=r_int, color=tuple(col.tolist()), thickness=-1, lineType=cv2.LINE_AA)

    if upscale > 1:
        canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
    return canvas
