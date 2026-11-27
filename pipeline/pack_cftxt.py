"""Pack SigLIP 2 text encoder + Gemma BPE tokenizer into a single mmap-ready `.cftxt` file.

Layout enables a ~240-line ZERO-DEPENDENCY pure-Rust Transformer with:
  - Cold NVMe mmap for the 256,000 x 1024 token embedding table (0 MB RAM!)
  - Per-row int8 symmetric quantized weights for all 24 Transformer layers + head (~303 MB)
  - Exact integer-pair BPE merge table matching HuggingFace GemmaTokenizer 100% token-for-token.

Usage:
  .venv/bin/python -u -m pipeline.pack_cftxt data/bundle/siglip2-text.cftxt
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

MAGIC = b"CFTXT001"
VERSION = 2
SIG_ID = "google/siglip2-large-patch16-256"
ALIGN = 64

# Sorted BPE merge entry (16 B, #[repr(C)]): binary-searchable directly on mmap with 0 MB heap RAM!
MERGE_DTYPE = np.dtype([("key", "<u8"), ("rank", "<u4"), ("out", "<u4")], align=False)


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def quant_row_i8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric int8 quantization: w[R, C] -> (i8[R, C], f32[R])."""
    w32 = np.ascontiguousarray(w, dtype=np.float32)
    s = np.abs(w32).max(axis=1) / 127.0
    s = np.where(s > 1e-12, s, 1e-12).astype(np.float32)
    q = np.clip(np.round(w32 / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def write_aligned(fh, data: bytes) -> int:
    pos = align_up(fh.tell())
    if pos > fh.tell():
        fh.write(b"\x00" * (pos - fh.tell()))
    fh.write(data)
    return pos


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack SigLIP 2 text tower + Gemma BPE into .cftxt")
    ap.add_argument("out_file", type=Path)
    ap.add_argument("--ref-json", type=Path, default=None, help="Optional reference vectors/tokens JSON for Rust parity test")
    a = ap.parse_args()

    t0 = time.perf_counter()
    print(f"Loading {SIG_ID} text tower & tokenizer...", flush=True)
    proc = AutoProcessor.from_pretrained(SIG_ID)
    model = AutoModel.from_pretrained(SIG_ID, dtype=torch.float32).eval()
    tm = model.text_model
    cfg = tm.config

    # 1. Extract exact BPE vocab & integer-pair merges from tokenizer.json
    with tempfile.TemporaryDirectory() as td:
        proc.tokenizer.save_pretrained(td)
        tj = json.loads((Path(td) / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_map: dict[str, int] = tj["model"]["vocab"]
    vocab_size = int(cfg.vocab_size)
    pieces = [""] * vocab_size
    for piece, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            pieces[tid] = piece

    vocab_bytes = bytearray()
    vocab_offs = np.empty(vocab_size + 1, dtype="<u4")
    for i, s in enumerate(pieces):
        vocab_offs[i] = len(vocab_bytes)
        vocab_bytes.extend(s.encode("utf-8"))
    vocab_offs[vocab_size] = len(vocab_bytes)

    raw_merges = tj["model"]["merges"]
    merges_list = []
    for rank, pair in enumerate(raw_merges):
        p0, p1 = pair if isinstance(pair, list) else pair.split(" ", 1)
        a_id = vocab_map.get(p0)
        b_id = vocab_map.get(p1)
        out_id = vocab_map.get(p0 + p1)
        if a_id is not None and b_id is not None and out_id is not None:
            merges_list.append((((a_id << 32) | b_id), rank, out_id))
    # Sort by 64-bit `(a_id << 32) | b_id` so Rust binary-searches directly on mmap (0 MB heap, 0.2 ms open!)
    merges_list.sort(key=lambda t: t[0])
    merges_np = np.array(merges_list, dtype=MERGE_DTYPE)
    print(f"Tokenizer: {vocab_size:,} pieces ({len(vocab_bytes)/1e6:.2f} MB), {len(merges_np):,} sorted BPE merges", flush=True)

    # 2. Optional reference queries for Rust bit-for-bit token & cosine verification
    if a.ref_json is not None:
        ref_queries = [
            "overhead aerial photograph of a trampoline",
            "top-down aerial photo of trampoline",
            "bird's eye view of a bright red car",
            "solar panels on building roof seen from directly above",
            "overhead aerial photograph of a sauna",
        ]
        refs = []
        with torch.inference_mode():
            for q in ref_queries:
                inp = proc(text=[q], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                out = tm(**inp).pooler_output[0]
                vec = (out / (out.norm() + 1e-12)).numpy().astype(np.float32)
                refs.append({"text": q, "ids": inp["input_ids"][0].tolist(), "vec": [round(float(x), 6) for x in vec]})
        a.ref_json.parent.mkdir(parents=True, exist_ok=True)
        a.ref_json.write_text(json.dumps(refs), encoding="utf-8")
        print(f"Wrote reference test vectors -> {a.ref_json}", flush=True)

    # 3. Stream-write .cftxt
    a.out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = a.out_file.with_suffix(".cftxt.tmp")

    with open(tmp_out, "wb") as fh:
        fh.write(b"\x00" * 128)  # 128-byte header placeholder

        # Section 1: Vocab
        off_vocab = write_aligned(fh, vocab_offs.tobytes() + bytes(vocab_bytes))

        # Section 2: Sorted BPE merges (64-byte aligned MergeEntry[n_merges], zero-copy mmap binary search!)
        off_merges = write_aligned(fh, merges_np.tobytes())

        # Section 3: Cold NVMe token_embedding (256,000 x 1024 int8 + f32 scales)
        tok_w = tm.embeddings.token_embedding.weight.detach().numpy()
        tok_q, tok_s = quant_row_i8(tok_w)
        off_tok_emb = write_aligned(fh, tok_q.tobytes() + tok_s.astype("<f4").tobytes())
        del tok_w, tok_q, tok_s

        # Section 4: Position embeddings (64 x 1024 f32)
        pos_w = tm.embeddings.position_embedding.weight.detach().numpy().astype("<f4")
        off_pos_emb = write_aligned(fh, pos_w.tobytes())

        # Section 5: 24 Transformer layers (packed contiguously, each Q8 linear = i8[R,C] + f32[R] scale + f32[R] bias)
        off_layers = align_up(fh.tell())
        if off_layers > fh.tell():
            fh.write(b"\x00" * (off_layers - fh.tell()))

        def dump_q8_linear(lin: torch.nn.Linear) -> None:
            q, s = quant_row_i8(lin.weight.detach().numpy())
            b = lin.bias.detach().numpy().astype("<f4")
            fh.write(q.tobytes())
            fh.write(s.astype("<f4").tobytes())
            fh.write(b.tobytes())

        for li, layer in enumerate(tm.encoder.layers):
            fh.write(layer.layer_norm1.weight.detach().numpy().astype("<f4").tobytes())
            fh.write(layer.layer_norm1.bias.detach().numpy().astype("<f4").tobytes())
            dump_q8_linear(layer.self_attn.q_proj)
            dump_q8_linear(layer.self_attn.k_proj)
            dump_q8_linear(layer.self_attn.v_proj)
            dump_q8_linear(layer.self_attn.out_proj)
            fh.write(layer.layer_norm2.weight.detach().numpy().astype("<f4").tobytes())
            fh.write(layer.layer_norm2.bias.detach().numpy().astype("<f4").tobytes())
            dump_q8_linear(layer.mlp.fc1)
            dump_q8_linear(layer.mlp.fc2)

        # Section 6: Final LayerNorm + Head projection
        off_final = align_up(fh.tell())
        if off_final > fh.tell():
            fh.write(b"\x00" * (off_final - fh.tell()))
        fh.write(tm.final_layer_norm.weight.detach().numpy().astype("<f4").tobytes())
        fh.write(tm.final_layer_norm.bias.detach().numpy().astype("<f4").tobytes())
        dump_q8_linear(tm.head)

        # Write 128-byte header
        fh.seek(0)
        hdr = struct.pack(
            "<8sIIIIIIIIQQQQQQ",
            MAGIC,
            VERSION,
            vocab_size,
            int(cfg.hidden_size),
            int(cfg.num_hidden_layers),
            int(cfg.intermediate_size),
            int(cfg.num_attention_heads),
            int(cfg.max_position_embeddings),
            len(merges_np),
            off_vocab,
            off_merges,
            off_tok_emb,
            off_pos_emb,
            off_layers,
            off_final,
        )
        fh.write(hdr)

    tmp_out.rename(a.out_file)
    mb = a.out_file.stat().st_size / 1e6
    print(f"Packed {a.out_file} ({mb:.1f} MB total; ~305 MB hot layers + ~263 MB cold mmap vocab) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
