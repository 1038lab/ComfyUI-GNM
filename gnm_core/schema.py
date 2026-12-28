from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCHEMA_VERSION = 1


@dataclasses.dataclass(frozen=True)
class GNMCamera:
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    image_size: tuple[int, int]

    @property
    def fx(self) -> float:
        return float(self.intrinsics[0, 0])

    @property
    def principal(self) -> tuple[float, float]:
        return (float(self.intrinsics[0, 2]), float(self.intrinsics[1, 2]))


@dataclasses.dataclass(frozen=True)
class GNMTrack:
    track_id: int
    valid: np.ndarray
    identity: np.ndarray
    expression: np.ndarray
    rotations: np.ndarray
    translation: np.ndarray
    landmarks_2d: np.ndarray | None = None
    landmarks_weights: np.ndarray | None = None
    bboxes: np.ndarray | None = None
    body_params: dict[str, np.ndarray] | None = None
    overrides: dict[int, dict[str, np.ndarray]] = dataclasses.field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.expression.shape[0])


@dataclasses.dataclass(frozen=True)
class GNMData:
    schema_version: int
    variant: str
    rotation_frame: str
    num_frames: int
    camera: GNMCamera
    tracks: tuple[GNMTrack, ...]
    shots: tuple[int, ...] = (0,)
    landmark_indices: np.ndarray | None = None
    connectivity: np.ndarray | None = None
    source_key: str = ""
    settings: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def width(self) -> int:
        return int(self.camera.image_size[0])

    @property
    def height(self) -> int:
        return int(self.camera.image_size[1])


def fingerprint_frames(frames_u8: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{frames_u8.shape}:{frames_u8.dtype}".encode("ascii"))
    t = frames_u8.shape[0]
    indices = np.unique(np.linspace(0, max(0, t - 1), min(32, max(1, t)), dtype=np.int32))
    for i in indices:
        small = cv2.resize(frames_u8[int(i)], (64, 64), interpolation=cv2.INTER_AREA)
        h.update(small.tobytes())
    return h.hexdigest()


def save_gnm_data(data: GNMData, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "cam_intrinsics": np.asarray(data.camera.intrinsics, dtype=np.float32),
        "cam_extrinsics": np.asarray(data.camera.extrinsics, dtype=np.float32),
    }
    if data.landmark_indices is not None:
        arrays["landmark_indices"] = np.asarray(data.landmark_indices, dtype=np.int32)
    if data.connectivity is not None:
        arrays["connectivity"] = np.asarray(data.connectivity, dtype=np.int32)

    track_meta = []
    for idx, tr in enumerate(data.tracks):
        p = f"t{idx}_"
        arrays[f"{p}valid"] = np.asarray(tr.valid, dtype=bool)
        arrays[f"{p}identity"] = np.asarray(tr.identity, dtype=np.float32)
        arrays[f"{p}expression"] = np.asarray(tr.expression, dtype=np.float32)
        arrays[f"{p}rotations"] = np.asarray(tr.rotations, dtype=np.float32)
        arrays[f"{p}translation"] = np.asarray(tr.translation, dtype=np.float32)
        has_lm = tr.landmarks_2d is not None
        has_w = tr.landmarks_weights is not None
        has_bb = tr.bboxes is not None
        if has_lm:
            arrays[f"{p}landmarks_2d"] = np.asarray(tr.landmarks_2d, dtype=np.float16)
        if has_w:
            arrays[f"{p}landmarks_weights"] = np.asarray(tr.landmarks_weights, dtype=np.float16)
        if has_bb:
            arrays[f"{p}bboxes"] = np.asarray(tr.bboxes, dtype=np.float32)
        body_keys = []
        if tr.body_params:
            for bk, bv in tr.body_params.items():
                arrays[f"{p}body_{bk}"] = np.asarray(bv)
                body_keys.append(bk)
        track_meta.append({
            "track_id": int(tr.track_id),
            "has_lm": has_lm,
            "has_w": has_w,
            "has_bb": has_bb,
            "body_keys": body_keys,
        })

    header = {
        "schema_version": int(data.schema_version),
        "variant": data.variant,
        "rotation_frame": data.rotation_frame,
        "num_frames": int(data.num_frames),
        "image_size": [int(data.camera.image_size[0]), int(data.camera.image_size[1])],
        "shots": [int(s) for s in data.shots],
        "source_key": data.source_key,
        "settings": data.settings,
        "tracks": track_meta,
    }
    arrays["header_json"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(dest)
    return dest


def load_gnm_data(path: str | Path) -> GNMData:
    with np.load(str(path), allow_pickle=False) as d:
        header = json.loads(d["header_json"].tobytes().decode("utf-8"))
        if int(header.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported GNM_DATA schema version: {header.get('schema_version')}")
        cam = GNMCamera(
            intrinsics=d["cam_intrinsics"].astype(np.float32),
            extrinsics=d["cam_extrinsics"].astype(np.float32),
            image_size=(int(header["image_size"][0]), int(header["image_size"][1])),
        )
        tracks: list[GNMTrack] = []
        for idx, tm in enumerate(header["tracks"]):
            p = f"t{idx}_"
            bp = None
            if tm.get("body_keys"):
                bp = {bk: d[f"{p}body_{bk}"] for bk in tm["body_keys"]}
            tracks.append(
                GNMTrack(
                    track_id=int(tm["track_id"]),
                    valid=d[f"{p}valid"].astype(bool),
                    identity=d[f"{p}identity"].astype(np.float32),
                    expression=d[f"{p}expression"].astype(np.float32),
                    rotations=d[f"{p}rotations"].astype(np.float32),
                    translation=d[f"{p}translation"].astype(np.float32),
                    landmarks_2d=d[f"{p}landmarks_2d"].astype(np.float32) if tm["has_lm"] else None,
                    landmarks_weights=d[f"{p}landmarks_weights"].astype(np.float32) if tm["has_w"] else None,
                    bboxes=d[f"{p}bboxes"].astype(np.float32) if tm["has_bb"] else None,
                    body_params=bp,
                )
            )
        return GNMData(
            schema_version=SCHEMA_VERSION,
            variant=str(header["variant"]),
            rotation_frame=str(header["rotation_frame"]),
            num_frames=int(header["num_frames"]),
            camera=cam,
            tracks=tuple(tracks),
            shots=tuple(int(s) for s in header.get("shots", [0])),
            landmark_indices=d["landmark_indices"].astype(np.int32) if "landmark_indices" in d.files else None,
            connectivity=d["connectivity"].astype(np.int32) if "connectivity" in d.files else None,
            source_key=str(header.get("source_key", "")),
            settings=dict(header.get("settings", {})),
        )
