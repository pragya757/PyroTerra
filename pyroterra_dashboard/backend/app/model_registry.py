from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

from .config import CANONICAL_S2_9, V2_ROOT

BASE_TR = V2_ROOT / "results" / "v29_model_training"

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "mtu_net": {
        "id": "mtu_net",
        "name": "MTU-Net",
        "architecture": "MTUNet",
        "description": "Shared-encoder U-Net baseline expecting 18-channel concatenated pre/post Sentinel-2 L2A input.",
        "required_roles": ["pre_fire", "post_fire"],
        "optional_roles": ["reference_mask"],
        "requires_terrain": False,
        "requires_watershed": False,
        "required_bands": list(CANONICAL_S2_9),
        "input_channels": 18,
        "checkpoints": {
            42: {
                "path": BASE_TR / "mtu_net_harmonized_v1/checkpoints/mtu_net_seed_42_best_inference.pt",
                "locked_threshold": 0.45,
            },
            123: {
                "path": BASE_TR / "mtu_net_harmonized_v1/checkpoints/mtu_net_seed_123_best_inference.pt",
                "locked_threshold": 0.50,
            },
            2024: {
                "path": BASE_TR / "mtu_net_harmonized_v1/checkpoints/mtu_net_seed_2024_best_inference.pt",
                "locked_threshold": 0.60,
            },
        },
    },
    "siamese_unet": {
        "id": "siamese_unet",
        "name": "Siamese U-Net (A1)",
        "architecture": "SiameseUNet",
        "description": "Shared-weight dual-branch temporal Siamese encoder with concat_diff fusion.",
        "required_roles": ["pre_fire", "post_fire"],
        "optional_roles": ["reference_mask"],
        "requires_terrain": False,
        "requires_watershed": False,
        "required_bands": list(CANONICAL_S2_9),
        "input_channels": 9,
        "checkpoints": {
            42: {
                "path": BASE_TR / "siamese_unet_harmonized_v1/checkpoints/siamese_unet_seed_42_best_inference.pt",
                "locked_threshold": 0.75,
            },
            123: {
                "path": BASE_TR / "siamese_unet_harmonized_v1/checkpoints/siamese_unet_seed_123_best_inference.pt",
                "locked_threshold": 0.60,
            },
            2024: {
                "path": BASE_TR / "siamese_unet_harmonized_v1/checkpoints/siamese_unet_seed_2024_best_inference.pt",
                "locked_threshold": 0.60,
            },
        },
    },
    "wst_mtunet": {
        "id": "wst_mtunet",
        "name": "WST-MTUNet (A5)",
        "architecture": "WSTMTUNet",
        "description": "Watershed-aware Siamese Temporal U-Net with 5-channel terrain FiLM & HydroBASINS L12 pooling.",
        "required_roles": ["pre_fire", "post_fire", "terrain_5band", "watershed_hybas_l12"],
        "optional_roles": ["watershed_valid_mask", "reference_mask"],
        "requires_terrain": True,
        "requires_watershed": True,
        "required_bands": list(CANONICAL_S2_9),
        "input_channels": 9,
        "terrain_channels": 5,
        "checkpoints": {
            42: {
                "path": BASE_TR / "wst_mtunet_harmonized_v1/checkpoints/wst_mtunet_seed_42_best_inference.pt",
                "locked_threshold": 0.45,
            },
            123: {
                "path": BASE_TR / "wst_mtunet_harmonized_v1/checkpoints/wst_mtunet_seed_123_best_inference.pt",
                "locked_threshold": 0.40,
            },
            2024: {
                "path": BASE_TR / "wst_mtunet_harmonized_v1/checkpoints/wst_mtunet_seed_2024_best_inference.pt",
                "locked_threshold": 0.80,
            },
        },
    },
}


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def list_models_public() -> List[Dict[str, Any]]:
    out = []
    for mid, spec in MODEL_REGISTRY.items():
        ck_list = []
        for seed, ck in spec["checkpoints"].items():
            p: Path = ck["path"]
            ck_list.append(
                {
                    "seed": seed,
                    "filename": p.name,
                    "exists": p.exists(),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else None,
                    "locked_threshold": ck["locked_threshold"],
                }
            )
        out.append(
            {
                "id": mid,
                "name": spec["name"],
                "architecture": spec["architecture"],
                "description": spec["description"],
                "required_roles": spec["required_roles"],
                "optional_roles": spec["optional_roles"],
                "requires_terrain": spec["requires_terrain"],
                "requires_watershed": spec["requires_watershed"],
                "required_bands": spec["required_bands"],
                "input_channels": spec["input_channels"],
                "terrain_channels": spec.get("terrain_channels", 0),
                "checkpoints": ck_list,
                "frozen": True,
            }
        )
    return out
