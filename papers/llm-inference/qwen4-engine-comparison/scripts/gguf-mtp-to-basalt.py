#!/usr/bin/env python3
"""Write a Basalt `--mtp-source` directory from a qwen4exp GGUF's next-n block (blk.<N>), without downloading anything.

Reverses llama.cpp's conversion/qwen4exp.py for the MTP block:
  - eh_proj = cat([fc_embedding, fc_hidden], dim=1)            -> split columns
  - indexer q_proj / k_proj (split from index_qk_proj)         -> concat rows
  - hc_*_down_inject = [input_mix_weight_down ; block_inject]  -> split rows (low_rank, hc_count)
  - ffn_gate_exps / ffn_up_exps                                -> experts.gate_up_proj [E, 2*FF, H] (gate first)
  - 1-D norm gammas were written +1 (Gemma zero-centred)       -> subtract 1 (Basalt adds it back)
Quantized tensors are dequantized and stored as BF16, so the drafter carries the GGUF's quantization error.

usage: python3 gguf-mtp-to-basalt.py MODEL-with-nextn.gguf OUT_DIR
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

src, out = sys.argv[1], Path(sys.argv[2])
r = GGUFReader(src)
kv = {k: f.contents() for k, f in r.fields.items() if k.startswith("qwen4exp.")}
n_blk = int(kv["qwen4exp.block_count"]) - 1
low_rank, hc_count = int(kv["qwen4exp.hyper_connection.low_rank"]), int(kv["qwen4exp.hyper_connection.count"])
T = {t.name[len(f"blk.{n_blk}."):]: t for t in r.tensors if t.name.startswith(f"blk.{n_blk}.")}
if not T:
    sys.exit(f"no blk.{n_blk} tensors: not a GGUF with a next-n block")


def f32(name):
    t = T.pop(name)
    a = dequantize(t.data, t.tensor_type).astype(np.float32)
    return a.reshape([int(x) for x in reversed(t.shape)])   # numpy order: [rows, cols] / [E, rows, cols]


def norm(name):
    return f32(name) - 1.0


out.mkdir(parents=True, exist_ok=True)
(out / "tensors").mkdir(exist_ok=True)
manifest = []


def put(hf, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")    # round to nearest even
    path = out / "tensors" / f"{hf}.bin"
    bf.tofile(path)
    manifest.append({"name": hf, "dtype": "BF16", "shape": list(a.shape), "bytes": bf.nbytes,
                     "file": f"tensors/{hf}.bin", "sha256": hashlib.sha256(bf.tobytes()).hexdigest(),
                     "source": f"{Path(src).name}:blk.{n_blk}"})
    print(f"{hf:60s} {list(a.shape)}")


eh = f32("nextn.eh_proj.weight")
half = eh.shape[1] // 2
put("mtp.fc_embedding.weight", eh[:, :half])
put("mtp.fc_hidden.weight", eh[:, half:])
put("mtp.pre_fc_norm_embedding.weight", norm("nextn.enorm.weight"))
put("mtp.pre_fc_norm_hidden.weight", norm("nextn.hnorm.weight"))
put("mtp.hyper_connection_mixer.hc_norm.weight", norm("nextn.hc_head_norm.weight"))
put("mtp.hyper_connection_mixer.input_mix_weight_down.weight", f32("nextn.hc_head_down.weight"))
put("mtp.hyper_connection_mixer.input_mix_weight_up.weight", f32("nextn.hc_head_up.weight"))

L = "mtp.layers.0."
for g, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
    di = f32(f"hc_{g}_down_inject.weight")
    if di.shape[0] != low_rank + hc_count:
        sys.exit(f"hc_{g}_down_inject has {di.shape[0]} rows, expected {low_rank}+{hc_count}")
    put(L + f"{hf}.input_mix_weight_down.weight", di[:low_rank])
    put(L + f"{hf}.block_inject_weight.weight", di[low_rank:])
    put(L + f"{hf}.input_mix_weight_up.weight", f32(f"hc_{g}_up.weight"))
    put(L + f"{hf}.hc_norm.weight", norm(f"hc_{g}_norm.weight"))

put(L + "self_attn.q_proj.weight", f32("attn_q.weight"))
put(L + "self_attn.k_proj.weight", f32("attn_k.weight"))
put(L + "self_attn.v_proj.weight", f32("attn_v.weight"))
put(L + "self_attn.o_proj.weight", f32("attn_output.weight"))
put(L + "self_attn.q_norm.weight", norm("attn_q_norm.weight"))
put(L + "self_attn.k_norm.weight", norm("attn_k_norm.weight"))
put(L + "self_attn.indexer.index_qk_proj.weight",
    np.concatenate([f32("indexer.q_proj.weight"), f32("indexer.k_proj.weight")], axis=0))
put(L + "self_attn.indexer.q_layernorm.weight", norm("indexer.q_norm.weight"))
put(L + "self_attn.indexer.k_layernorm.weight", norm("indexer.k_norm.weight"))

put(L + "mlp.gate.weight", f32("ffn_gate_inp.weight"))
put(L + "mlp.shared_expert_gate.weight", f32("ffn_gate_inp_shexp.weight").reshape(1, -1))
put(L + "mlp.shared_expert.gate_proj.weight", f32("ffn_gate_shexp.weight"))
put(L + "mlp.shared_expert.up_proj.weight", f32("ffn_up_shexp.weight"))
put(L + "mlp.shared_expert.down_proj.weight", f32("ffn_down_shexp.weight"))
put(L + "mlp.experts.gate_up_proj", np.concatenate([f32("ffn_gate_exps.weight"), f32("ffn_up_exps.weight")], axis=1))
put(L + "mlp.experts.down_proj", f32("ffn_down_exps.weight"))

if T:
    sys.exit(f"unmapped GGUF tensors: {sorted(T)}")
(out / "mtp-manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"{len(manifest)} tensors -> {out}")
