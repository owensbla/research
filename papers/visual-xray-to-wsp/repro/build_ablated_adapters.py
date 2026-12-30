#!/usr/bin/env python3
"""Build Helium-guided layer-ablated PEFT rank-1 adapters and matched 4-site orthogonal control.

Writes:
  1. Exact BF16 safetensors subsets (zero requantization, exact byte preservation) from
     `thinkingless_peft` for causal factorial decomposition of Helium's blind Safe-Core vs
     Danger-Layer predictions (`helium_no_early_8`, `helium_safe_7`, `helium_b5b6_4`, `danger_only_4`).
  2. `orth_b5b6_4`: Matched 4-site orthogonal control at the exact same four sites
     (`L27, L31, L35, L39` `self_attn.o_proj`), sliced from `thinkingless_control`,
     Gram-Schmidt orthogonalized against `helium_b5b6_4`'s write vectors `lora_B`, and
     per-site norm-matched in FP32 before BF16 round-to-nearest-even encoding.

Verifies per-site Frobenius norms and orthogonality from the written BF16 safetensors
and records them in `repro/adapters/ablation_manifest.json`.
"""

import json
import struct
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent / "adapters"
SRC_DIR = BASE_DIR / "thinkingless_peft"
SRC_ST = SRC_DIR / "adapter_model.safetensors"
SRC_CFG = SRC_DIR / "adapter_config.json"
CTRL_DIR = BASE_DIR / "thinkingless_control"
CTRL_ST = CTRL_DIR / "adapter_model.safetensors"


def read_raw_safetensors(path: Path) -> tuple[dict, bytes, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Required safetensors file missing: {path}")
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        body = f.read()
    return hdr, body, 8 + hlen


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32).reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 serialization."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    return u16.tobytes()


def load_decoded_bf16(path: Path) -> dict[str, np.ndarray]:
    hdr, body, _ = read_raw_safetensors(path)
    out = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        if meta["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 tensor for {k}, got {meta['dtype']}")
        o0, o1 = meta["data_offsets"]
        out[k] = bf16_bytes_to_f32(body[o0:o1], meta["shape"])
    return out


def compute_adapter_norms(st_path: Path) -> tuple[dict[str, float], float]:
    tensors = load_decoded_bf16(st_path)
    sites = sorted({k.rsplit(".lora_", 1)[0] for k in tensors})
    per_site = {}
    total = 0.0
    for site in sites:
        a = tensors[f"{site}.lora_A.weight"].ravel()
        b = tensors[f"{site}.lora_B.weight"].ravel()
        fnorm = float(np.linalg.norm(a) * np.linalg.norm(b))
        layer_idx = int(site.split("layers.")[1].split(".")[0])
        mod = site.split("self_attn.")[1]
        per_site[f"L{layer_idx:02d}.{mod}"] = round(fnorm, 6)
        total += fnorm
    return per_site, round(total, 6)


def write_subset_safetensors(
    src_hdr: dict,
    src_body: bytes,
    keep_layers: set[int],
    out_dir: Path,
    base_cfg: dict,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    new_hdr = {}
    if "__metadata__" in src_hdr:
        new_hdr["__metadata__"] = src_hdr["__metadata__"]

    chunks = []
    offset = 0
    kept_keys = []
    for k in sorted(src_hdr.keys()):
        if k == "__metadata__":
            continue
        layer_idx = int(k.split("layers.")[1].split(".")[0])
        if layer_idx not in keep_layers:
            continue
        meta = src_hdr[k]
        o0, o1 = meta["data_offsets"]
        raw = src_body[o0:o1]
        new_hdr[k] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
        kept_keys.append(k)

    if len(kept_keys) != len(keep_layers) * 2:
        raise RuntimeError(
            f"Expected {len(keep_layers) * 2} tensors for layers {sorted(keep_layers)}, got {len(kept_keys)}"
        )

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    with open(out_dir / "adapter_model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)

    mods = set()
    for k in kept_keys:
        if "self_attn.o_proj" in k:
            mods.add("o_proj")
        if "self_attn.gate_proj" in k:
            mods.add("gate_proj")
    cfg = dict(base_cfg)
    cfg["target_modules"] = sorted(mods)
    with open(out_dir / "adapter_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    return kept_keys


def write_matched_4site_orthogonal_control(
    peft_st: Path,
    ctrl_st: Path,
    keep_layers: set[int],
    out_dir: Path,
    base_cfg: dict,
) -> dict:
    """Build exact 4-site per-layer norm-matched orthogonal control from thinkingless_control."""
    peft_tensors = load_decoded_bf16(peft_st)
    ctrl_hdr, ctrl_body, _ = read_raw_safetensors(ctrl_st)
    ctrl_tensors = load_decoded_bf16(ctrl_st)

    out_dir.mkdir(parents=True, exist_ok=True)
    new_hdr = {
        "__metadata__": {
            "source": "thinkingless_control sliced to L27,L31,L35,L39; Gram-Schmidt orthogonalized to helium_b5b6_4 lora_B and per-site norm-matched in FP32 -> BF16 RNE",
            "matched_reference": "helium_b5b6_4",
        }
    }

    chunks = []
    offset = 0
    kept_keys = []
    sites = sorted(
        {
            k.rsplit(".lora_", 1)[0]
            for k in ctrl_tensors
            if int(k.split("layers.")[1].split(".")[0]) in keep_layers
        }
    )
    if len(sites) != len(keep_layers):
        raise RuntimeError(f"Expected {len(keep_layers)} control sites, found {len(sites)}")

    for site in sites:
        ka = f"{site}.lora_A.weight"
        kb = f"{site}.lora_B.weight"
        a_peft = peft_tensors[ka].astype(np.float64)
        b_peft = peft_tensors[kb].astype(np.float64)
        a_ctrl = ctrl_tensors[ka].astype(np.float64)
        b_ctrl = ctrl_tensors[kb].astype(np.float64)

        # Orthogonalize B_ctrl against B_peft (already ~1e-5 in upstream control, tighten in FP64)
        bp_flat = b_peft.ravel()
        bc_flat = b_ctrl.ravel()
        proj = np.dot(bc_flat, bp_flat) / np.dot(bp_flat, bp_flat)
        b_orth = (bc_flat - proj * bp_flat).reshape(b_ctrl.shape)

        # Exact per-site factor norm match: ||A_orth||_2 == ||A_peft||_2 and ||B_orth||_2 == ||B_peft||_2
        a_orth = a_ctrl * (np.linalg.norm(a_peft) / np.linalg.norm(a_ctrl))
        b_orth = b_orth * (np.linalg.norm(b_peft) / np.linalg.norm(b_orth))

        for k, arr in ((ka, a_orth), (kb, b_orth)):
            raw = f32_to_bf16_bytes(arr.astype(np.float32))
            new_hdr[k] = {
                "dtype": "BF16",
                "shape": list(arr.shape),
                "data_offsets": [offset, offset + len(raw)],
            }
            chunks.append(raw)
            offset += len(raw)
            kept_keys.append(k)

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    out_st = out_dir / "adapter_model.safetensors"
    with open(out_st, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)

    cfg = dict(base_cfg)
    cfg["target_modules"] = ["o_proj"]
    with open(out_dir / "adapter_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # Re-read the written BF16 safetensors and verify exact norm & orthogonality
    written = load_decoded_bf16(out_st)
    orth_checks = {}
    max_abs_cos_b = 0.0
    max_rel_norm_err = 0.0
    for site in sites:
        ka = f"{site}.lora_A.weight"
        kb = f"{site}.lora_B.weight"
        ap, bp = peft_tensors[ka].ravel(), peft_tensors[kb].ravel()
        ao, bo = written[ka].ravel(), written[kb].ravel()
        norm_peft = float(np.linalg.norm(ap) * np.linalg.norm(bp))
        norm_orth = float(np.linalg.norm(ao) * np.linalg.norm(bo))
        rel_err = abs(norm_orth - norm_peft) / norm_peft
        cos_b = float(np.dot(bp, bo) / (np.linalg.norm(bp) * np.linalg.norm(bo)))
        cos_a = float(np.dot(ap, ao) / (np.linalg.norm(ap) * np.linalg.norm(ao)))
        max_abs_cos_b = max(max_abs_cos_b, abs(cos_b))
        max_rel_norm_err = max(max_rel_norm_err, rel_err)
        layer_idx = int(site.split("layers.")[1].split(".")[0])
        orth_checks[f"L{layer_idx:02d}.o_proj"] = {
            "peft_frobenius_norm": round(norm_peft, 6),
            "orth_frobenius_norm": round(norm_orth, 6),
            "rel_norm_err": round(rel_err, 6),
            "cos_B_vs_peft": round(cos_b, 8),
            "cos_A_vs_peft": round(cos_a, 6),
        }
        if abs(cos_b) >= 1e-4:
            raise ValueError(f"Orthogonality check failed at L{layer_idx}: cos_B={cos_b}")
        if rel_err >= 1e-3:
            raise ValueError(f"Per-site norm match failed at L{layer_idx}: rel_err={rel_err}")

    per_site_norms, sum_norm = compute_adapter_norms(out_st)
    return {
        "layers": sorted(keep_layers),
        "num_sites": len(kept_keys) // 2,
        "num_tensors": len(kept_keys),
        "bytes": out_st.stat().st_size,
        "per_site_frobenius_norms": per_site_norms,
        "sum_frobenius_norm": sum_norm,
        "source": "thinkingless_control (per-site norm-matched + Gram-Schmidt orthogonalized to helium_b5b6_4)",
        "max_abs_cos_B_vs_helium_b5b6_4": round(max_abs_cos_b, 8),
        "max_per_site_rel_norm_err": round(max_rel_norm_err, 6),
        "site_verification": orth_checks,
    }


def main() -> None:
    if not SRC_CFG.is_file():
        raise FileNotFoundError(f"Required adapter config missing: {SRC_CFG}")
    hdr, body, _ = read_raw_safetensors(SRC_ST)
    with open(SRC_CFG, "r") as f:
        base_cfg = json.load(f)

    variants = {
        # Drops Helium's early danger layers (L3, L7, L11); keeps mid/late highway + L51.gate_proj
        "helium_no_early_8": {15, 19, 23, 27, 31, 35, 39, 51},
        # Drops ALL four Helium danger sites (L3, L7, L11, L51); keeps mid/late highway only
        "helium_safe_7": {15, 19, 23, 27, 31, 35, 39},
        # Pure Helium Rank-2/3 B5+B6 core (L27, L31, L35, L39)
        "helium_b5b6_4": {27, 31, 35, 39},
        # Exact complement of helium_safe_7: ONLY Helium's blind-flagged danger layers
        "danger_only_4": {3, 7, 11, 51},
    }

    manifest = {}
    for name, layers in variants.items():
        out_dir = BASE_DIR / name
        kept = write_subset_safetensors(hdr, body, layers, out_dir, base_cfg)
        out_st = out_dir / "adapter_model.safetensors"
        st_size = out_st.stat().st_size
        per_site, sum_norm = compute_adapter_norms(out_st)
        manifest[name] = {
            "layers": sorted(layers),
            "num_sites": len(kept) // 2,
            "num_tensors": len(kept),
            "bytes": st_size,
            "per_site_frobenius_norms": per_site,
            "sum_frobenius_norm": sum_norm,
        }
        print(
            f"Built {name:20s}: {len(kept)//2:2d} sites ({st_size:,} bytes) "
            f"sum_F={sum_norm:.6f} layers={sorted(layers)}"
        )

    # Matched 4-site orthogonal control at the exact same four sites (L27, L31, L35, L39)
    orth_info = write_matched_4site_orthogonal_control(
        SRC_ST, CTRL_ST, {27, 31, 35, 39}, BASE_DIR / "orth_b5b6_4", base_cfg
    )
    manifest["orth_b5b6_4"] = orth_info
    print(
        f"Built {'orth_b5b6_4':20s}: {orth_info['num_sites']:2d} sites ({orth_info['bytes']:,} bytes) "
        f"sum_F={orth_info['sum_frobenius_norm']:.6f} max|cos_B|={orth_info['max_abs_cos_B_vs_helium_b5b6_4']:.2e} "
        f"max_rel_err={orth_info['max_per_site_rel_norm_err']:.2e}"
    )

    with open(BASE_DIR / "ablation_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()

