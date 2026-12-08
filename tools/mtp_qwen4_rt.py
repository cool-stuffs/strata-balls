"""tools/mtp_qwen4_rt.py - extract the in-file MTP draft layer (blk.40) from a Qwen4-35B-A3B GGUF.

    python tools/mtp_qwen4_rt.py --gguf <model>-00001-of-00002.gguf --out <pack>/mtp-rt

Writes the runtime directory expected by `MtpDrafter` (use with `--mtp-hnorm stream`):
  experts.bin   NE routed experts in Strata's Q2_0 blob layout (`256 * 884,736` B for H=2048, FF=512).
                Copied losslessly when the GGUF stores Q2_0, otherwise dequantized and quantized to Q2_0.
  dense.bin     Draft-head dense weights:
                  * F32 norms kept raw (GGUF norms already carry the +1 offset)
                  * eh_proj column-split into `fc_embedding.weight` + `fc_hidden.weight` (Q8_0)
                  * `hc_{attn,ffn}_down_inject` split into `*_down` + `*_inject` (BF16)
                  * `nextn.hc_head_*` mapped to `hyper_connection_mixer.*` (F32 norm, BF16 mixers)
                  * attention / shared-expert projections quantized to Q8_0 (when stored as float/other quant)
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402
import iq_pack as IP  # noqa: E402
import mtp_pack as MP  # noqa: E402
import mtp_rt as MR  # noqa: E402


def to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Float32 array -> uint16 BF16 (round-to-nearest-even)."""
    x = np.ascontiguousarray(f32, dtype=np.float32)
    u = x.view(np.uint32)
    rounding = ((u >> 16) & 1) + np.uint32(0x7FFF)
    return ((u + rounding) >> 16).astype("<u2")


def to_q8_0_bytes(raw: np.ndarray, t: G.TensorInfo) -> bytes:
    """GGUF tensor -> Q8_0 bytes; preserves Q8_0 bytes verbatim when ne0 % 32 == 0, else dequant->q8_0."""
    if t.type_name == "Q8_0":
        return raw.tobytes()
    ne0 = int(t.shape[0])
    ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
    f32 = IP.dequantize(raw, t.type_name).reshape(ne1, ne0)
    return MR.q8_0(f32)


def q2_blob_of(gate: np.ndarray, up: np.ndarray, down: np.ndarray, H: int, FF: int) -> bytes:
    """gate, up: (FF, H/64*18) uint8; down: (H, FF/64*18) uint8 -> Strata Q2_0 blob."""
    gub = np.empty((2 * FF, H // 64, 18), dtype=np.uint8)
    gub[0::2] = gate.reshape(FF, H // 64, 18)
    gub[1::2] = up.reshape(FF, H // 64, 18)
    dnb = down.reshape(H, FF // 64, 18)
    return b"".join((
        gub[:, :, 2:].tobytes(),
        dnb[:, :, 2:].tobytes(),
        gub[:, :, :2].tobytes(),
        dnb[:, :, :2].tobytes(),
    ))


def emit_experts(model: IP.Model, layer: int, out_path: pathlib.Path) -> tuple[int, int, int]:
    t_g = model.where[f"blk.{layer}.ffn_gate_exps.weight"][1]
    t_u = model.where[f"blk.{layer}.ffn_up_exps.weight"][1]
    t_d = model.where[f"blk.{layer}.ffn_down_exps.weight"][1]
    H, FF, NE = int(t_g.shape[0]), int(t_g.shape[1]), int(t_g.shape[2])
    assert int(t_u.shape[0]) == H and int(t_u.shape[1]) == FF and int(t_u.shape[2]) == NE
    assert int(t_d.shape[0]) == FF and int(t_d.shape[1]) == H and int(t_d.shape[2]) == NE
    blob_bytes = 3 * (H * FF * 18 // 64)

    g_raw = model.bytes(t_g.name).reshape(NE, -1)
    u_raw = model.bytes(t_u.name).reshape(NE, -1)
    d_raw = model.bytes(t_d.name).reshape(NE, -1)

    with open(out_path, "wb") as fo:
        for e in range(NE):
            if t_g.type_name == "Q2_0":
                gb = g_raw[e]
            else:
                gb = MP.q2_0(IP.dequantize(g_raw[e], t_g.type_name).reshape(FF, H))
            if t_u.type_name == "Q2_0":
                ub = u_raw[e]
            else:
                ub = MP.q2_0(IP.dequantize(u_raw[e], t_u.type_name).reshape(FF, H))
            if t_d.type_name == "Q2_0":
                db = d_raw[e]
            else:
                db = MP.q2_0(IP.dequantize(d_raw[e], t_d.type_name).reshape(H, FF))
            blob = q2_blob_of(gb, ub, db, H, FF)
            assert len(blob) == blob_bytes, (len(blob), blob_bytes)
            fo.write(blob)
    return H, FF, NE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True, help="shard 1 of the Qwen4 GGUF")
    ap.add_argument("--out", required=True, help="output runtime directory")
    ap.add_argument("--layer", type=int, default=-1, help="MTP block index (default: block_count - nextn_predict_layers)")
    a = ap.parse_args()

    src = pathlib.Path(a.gguf).absolute()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = IP.Model(src)
    meta = model.files[0].metadata

    layer = a.layer
    if layer < 0:
        arch = meta.get("general.architecture", "qwen4exp")
        bc = int(meta.get(f"{arch}.block_count", 41))
        mtp = int(meta.get(f"{arch}.nextn_predict_layers", 1) or 1)
        layer = bc - mtp

    hc = 4
    arch = meta.get("general.architecture")
    if isinstance(arch, str):
        for k in (f"{arch}.hc_num_streams", f"{arch}.hc_count"):
            if k in meta:
                hc = int(meta[k])
                break

    H, FF, NE = emit_experts(model, layer, out / "experts.bin")
    pfx = f"blk.{layer}."
    lines: list[str] = []
    off = 0

    with open(out / "dense.bin", "wb") as f:
        def write_entry(name: str, kind: str, rows: int, cols: int, raw_bytes: bytes) -> None:
            nonlocal off
            pad = (-off) % 256
            if pad:
                f.write(b"\0" * pad)
                off += pad
            f.write(raw_bytes)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw_bytes)}")
            off += len(raw_bytes)

        def write_f32_raw(dst_name: str, src_name: str) -> None:
            _, t, _, _ = model.where[pfx + src_name]
            arr = IP.dequantize(model.bytes(t.name), t.type_name).astype("<f4")
            write_entry(dst_name, "f32", 1, arr.size, arr.tobytes())

        def write_bf16(dst_name: str, src_name: str) -> None:
            _, t, _, _ = model.where[pfx + src_name]
            ne0 = int(t.shape[0])
            ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
            if t.type_name == "BF16":
                raw = model.bytes(t.name).tobytes()
            else:
                f32 = IP.dequantize(model.bytes(t.name), t.type_name)
                raw = to_bf16_u16(f32).tobytes()
            write_entry(dst_name, "bf16", ne1, ne0, raw)

        def write_q8(dst_name: str, src_name: str) -> None:
            _, t, _, _ = model.where[pfx + src_name]
            ne0 = int(t.shape[0])
            ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
            write_entry(dst_name, "q8_0", ne1, ne0, to_q8_0_bytes(model.bytes(t.name), t))

        # 1. NextN norms (raw F32, no +1) and column-split eh_proj -> fc_embedding + fc_hidden
        write_f32_raw("pre_fc_norm_embedding.weight", "nextn.enorm.weight")
        write_f32_raw("pre_fc_norm_hidden.weight", "nextn.hnorm.weight")

        eh_name = pfx + "nextn.eh_proj.weight"
        _, t_eh, _, _ = model.where[eh_name]
        eh_ne0, eh_ne1 = int(t_eh.shape[0]), int(t_eh.shape[1])
        assert eh_ne0 == 2 * eh_ne1, f"{eh_name}: expected [2*N, N], got {t_eh.shape}"
        eh_f32 = IP.dequantize(model.bytes(eh_name), t_eh.type_name).reshape(eh_ne1, eh_ne0)
        write_entry("fc_embedding.weight", "q8_0", eh_ne1, eh_ne1, MR.q8_0(eh_f32[:, :eh_ne1]))
        write_entry("fc_hidden.weight", "q8_0", eh_ne1, eh_ne1, MR.q8_0(eh_f32[:, eh_ne1:]))

        # 2. Hyper-connection norms, up, and split down_inject (or separate down + inject)
        for src_kind, dst_kind in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            write_f32_raw(f"{dst_kind}.hc_norm.weight", f"hc_{src_kind}_norm.weight")
            write_bf16(f"{dst_kind}.input_mix_weight_up.weight", f"hc_{src_kind}_up.weight")
            di_name = pfx + f"hc_{src_kind}_down_inject.weight"
            if di_name in model.where:
                _, t_di, _, _ = model.where[di_name]
                di_ne0, di_ne1 = int(t_di.shape[0]), int(t_di.shape[1])
                assert di_ne1 > hc, f"{di_name}: unexpected shape {t_di.shape}"
                lr = di_ne1 - hc
                f32 = IP.dequantize(model.bytes(di_name), t_di.type_name).reshape(di_ne1, di_ne0)
                write_entry(f"{dst_kind}.input_mix_weight_down.weight", "bf16", lr, di_ne0,
                            to_bf16_u16(f32[:lr]).tobytes())
                write_entry(f"{dst_kind}.block_inject_weight.weight", "bf16", hc, di_ne0,
                            to_bf16_u16(f32[lr:]).tobytes())
            else:
                write_bf16(f"{dst_kind}.input_mix_weight_down.weight", f"hc_{src_kind}_down.weight")
                write_bf16(f"{dst_kind}.block_inject_weight.weight", f"hc_{src_kind}_inject.weight")

        # 3. Draft head mixer: nextn.hc_head_* -> hyper_connection_mixer.*
        write_f32_raw("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight")
        write_bf16("hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight")
        write_bf16("hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight")

        # 4. Self-attention
        write_q8("self_attn.q_proj.weight", "attn_q.weight")
        write_q8("self_attn.k_proj.weight", "attn_k.weight")
        write_q8("self_attn.v_proj.weight", "attn_v.weight")
        write_q8("self_attn.o_proj.weight", "attn_output.weight")
        write_f32_raw("self_attn.q_norm.weight", "attn_q_norm.weight")
        write_f32_raw("self_attn.k_norm.weight", "attn_k_norm.weight")

        # 5. MoE routers and shared expert
        write_bf16("mlp.gate.weight", "ffn_gate_inp.weight")
        write_bf16("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight")
        write_q8("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight")
        write_q8("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight")
        write_q8("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight")

    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    blob_size = 3 * (H * FF * 18 // 64)
    print(f"blk.{layer} -> experts.bin {NE}x{blob_size} B, dense.bin {off} B, {len(lines)} tensors -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
