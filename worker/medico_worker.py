#!/usr/bin/env python3
"""
MEDICO AI Foundry — Real Configurable PyTorch / Google Colab Worker
-------------------------------------------------------------------
Replaces the legacy TinyCausalLM prototype completely.

Key Guarantees:
1. Constructs the EXACT `MedicoTransformer` from the job's `architectureConfig`.
2. Uses the EXACT saved `medico_bpe_v1` tokenizer (never raw UTF-8 bytes).
3. Rejects empty, malformed, or too-small datasets with a clear error (no fake fallback text).
4. Computes independent held-out validation loss & perplexity (`None` if val split empty; NEVER copies train loss).
5. Reports real device (`cuda`, `mps`, or `cpu`) and VRAM usage accurately.
6. Supports AMP (on CUDA only), gradient accumulation, gradient clipping, cancellation polling, and checkpoint resume.
7. Uploads actual `.pt` checkpoint bytes so the Foundry server computes authoritative SHA-256 checksums.
8. Polls for inference requests, reloads the exact verified checkpoint + config + tokenizer, and runs `.generate()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    print("requests is required. Install with: pip install requests", file=sys.stderr)
    sys.exit(1)

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is required. Install with: pip install torch", file=sys.stderr)
    sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from medico_model import MedicoConfig, MedicoTransformer
from medico_tokenizer import (
    MedicoTokenizer,
    encode_dataset_stream,
    parse_jsonl_rows,
    verify_tokenizer_model_compatibility,
)


def build_auth_headers(token: Optional[str] = None, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    resolved = token if token is not None else os.environ.get("FOUNDRY_WORKER_TOKEN", "").strip()
    if resolved:
        headers["Authorization"] = f"Bearer {resolved}"
    if extra:
        headers.update(extra)
    return headers


def detect_device_info() -> Dict[str, Any]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "deviceType": "cuda",
            "torchDevice": torch.device("cuda"),
            "gpuModel": props.name,
            "vramTotalGb": round(props.total_memory / (1024 ** 3), 2),
            "cudaVersion": torch.version.cuda or "unknown",
        }
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return {
            "deviceType": "mps",
            "torchDevice": torch.device("mps"),
            "gpuModel": "Apple Silicon (MPS)",
            "vramTotalGb": 0.0,
            "cudaVersion": "mps",
        }
    return {
        "deviceType": "cpu",
        "torchDevice": torch.device("cpu"),
        "gpuModel": f"CPU ({platform.processor() or platform.machine() or 'unknown'})",
        "vramTotalGb": 0.0,
        "cudaVersion": "none",
    }


def query_gpu_utilization_pct() -> int:
    """Reads live GPU utilization from nvidia-smi when available; returns 0 otherwise."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            first_line = out.splitlines()[0].strip()
            return max(0, min(100, int(float(first_line))))
    except Exception:
        pass
    return 0


def assert_json_response(resp: requests.Response, context: str) -> Dict[str, Any]:
    """Fails clearly if FOUNDRY_URL redirects to an HTML cookie/auth login page."""
    ctype = resp.headers.get("content-type", "")
    text_head = resp.text[:200].lstrip()
    if "text/html" in ctype.lower() or text_head.lower().startswith(("<!doctype", "<html")):
        raise RuntimeError(
            f"{context} returned HTML instead of JSON (HTTP {resp.status_code}, url={resp.url}). "
            "Verify FOUNDRY_URL is publicly reachable without interactive browser cookies "
            "(do not use an auth-gated ais-dev preview URL from Google Colab)."
        )
    resp.raise_for_status()
    return resp.json()


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def run_preflight(base_url: str, require_cuda: bool) -> Dict[str, Any]:
    """Validates environment, CUDA, Foundry backend reachability, and job contract without training."""
    dev = detect_device_info()
    print(f"[Preflight] Python={platform.python_version()} | PyTorch={torch.__version__} | requests={requests.__version__}")
    print(
        f"[Preflight] Device={dev['deviceType'].upper()} | GPU={dev['gpuModel']} "
        f"| VRAM={dev['vramTotalGb']} GB | CUDA={dev['cudaVersion']}"
    )
    if require_cuda and dev["deviceType"] != "cuda":
        raise RuntimeError(
            "CUDA GPU is required (--require-cuda) but torch.cuda.is_available() is False. "
            "In Google Colab, select Runtime -> Change runtime type -> T4 GPU."
        )

    health_resp = requests.get(f"{base_url}/api/health", timeout=15)
    health = assert_json_response(health_resp, "GET /api/health")
    print(f"[Preflight] /api/health OK: {health}")

    snap_resp = requests.get(f"{base_url}/api/snapshot", timeout=20)
    snap = assert_json_response(snap_resp, "GET /api/snapshot")
    archs = snap.get("architectures", [])
    toks = snap.get("tokenizers", [])
    dss = snap.get("datasets", [])
    print(f"[Preflight] /api/snapshot OK: architectures={len(archs)} tokenizers={len(toks)} datasets={len(dss)}")
    if not archs or not toks or not dss:
        raise RuntimeError("Foundry snapshot is missing architectures, tokenizers, or datasets.")

    nano = next((a for a in archs if a.get("id") == "arch-medico-lm-nano"), archs[0])
    tok_meta = toks[0]
    tok_full = assert_json_response(
        requests.get(f"{base_url}/api/tokenizers/{tok_meta['id']}", timeout=15),
        f"GET /api/tokenizers/{tok_meta['id']}",
    )
    tokenizer = MedicoTokenizer.from_dict(tok_full)
    cfg = MedicoConfig.from_dict(nano, tokenizer_vocab_size=tokenizer.vocab_size)
    cfg_errors = cfg.validate()
    if cfg_errors:
        raise RuntimeError(f"Architecture validation failed for {cfg.name}: {'; '.join(cfg_errors)}")
    print(
        f"[Preflight] Architecture OK: {cfg.name} v{cfg.version} | layers={cfg.num_layers} hidden={cfg.hidden_size} "
        f"heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} vocab={cfg.vocab_size} pos={cfg.positional_encoding}"
    )

    ds = next((d for d in dss if d.get("id") == "ds-medico-qa-bilingual-seed"), dss[0])
    stats = assert_json_response(
        requests.post(
            f"{base_url}/api/datasets/{ds['id']}/stats",
            json={"tokenizerId": tokenizer.id, "contextLength": 256},
            timeout=20,
        ),
        f"POST /api/datasets/{ds['id']}/stats",
    )
    if not stats.get("ready"):
        raise RuntimeError(f"Dataset {ds['id']} is not ready for training: {stats.get('errors')}")
    print(
        f"[Preflight] Dataset OK: {ds['id']} | train_tokens={stats['trainTokens']['totalTokens']} "
        f"val_tokens={stats['valTokens']['totalTokens']} validationAvailable={stats['validationAvailable']}"
    )
    return {"device": dev, "architecture": nano, "tokenizer": tokenizer, "dataset": ds, "stats": stats}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def report_job_failure(base_url: str, job_id: str, message: str, token: Optional[str] = None) -> None:
    print(f"[Worker] FAIL {job_id}: {message}", file=sys.stderr)
    try:
        requests.post(
            f"{base_url}/api/training/jobs/{job_id}/fail",
            json={"errorMessage": message[:1000]},
            headers=build_auth_headers(token),
            timeout=15,
        )
    except Exception as exc:
        print(f"[Worker] Could not post failure status: {exc}", file=sys.stderr)


def check_job_cancelled(base_url: str, job_id: str, token: Optional[str] = None) -> bool:
    try:
        resp = requests.get(
            f"{base_url}/api/training/jobs/{job_id}/status",
            headers=build_auth_headers(token),
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("status") == "cancelled"
    except Exception:
        pass
    return False


def compute_cosine_lr(base_lr: float, step: int, total_steps: int, warmup_steps: int = 2) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return base_lr * (step / warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    min_lr = base_lr * 0.1
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def build_batch(
    tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - seq_len - 1
    if max_start <= 0:
        raise ValueError(
            f"Token stream length ({len(tokens)}) is too short for seq_len={seq_len}. "
            "Need at least seq_len + 2 tokens."
        )
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([tokens[s : s + seq_len] for s in starts]).to(device)
    y = torch.stack([tokens[s : s + seq_len] for s in starts]).to(device)
    return x, y


@torch.no_grad()
def evaluate_validation_loss(
    model: MedicoTransformer,
    val_tokens: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    max_batches: int = 4,
) -> Optional[float]:
    if len(val_tokens) < seq_len + 2:
        return None
    model.eval()
    losses: List[float] = []
    max_start = len(val_tokens) - seq_len - 1
    for i in range(max_batches):
        start_idx = (i * seq_len) % max(1, max_start)
        end_candidates = [min(max_start, start_idx + b) for b in range(batch_size)]
        x = torch.stack([val_tokens[s : s + seq_len] for s in end_candidates]).to(device)
        y = x.clone()
        _, loss = model(x, labels=y)
        if loss is not None and math.isfinite(float(loss.item())):
            losses.append(float(loss.item()))
    model.train()
    if not losses:
        return None
    return sum(losses) / len(losses)


def upload_checkpoint_chunked(
    base_url: str,
    job_id: str,
    ckpt_path: str,
    step: int,
    epoch: float,
    train_loss: float,
    val_loss: Optional[float],
    perplexity: Optional[float],
    digest: str,
    chunk_size_bytes: int = 4 * 1024 * 1024,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    total_bytes = os.path.getsize(ckpt_path)
    init_resp = requests.post(
        f"{base_url}/api/training/jobs/{job_id}/checkpoint/upload/init",
        json={
            "step": step,
            "epoch": round(epoch, 3),
            "format": "pytorch_pt",
            "totalBytes": total_bytes,
            "chunkSizeBytes": chunk_size_bytes,
            "workerSha256": digest,
            "trainLoss": round(train_loss, 5),
            "valLoss": round(val_loss, 5) if val_loss is not None else None,
            "perplexity": round(perplexity, 3) if perplexity is not None else None,
        },
        headers=build_auth_headers(token),
        timeout=30,
    )
    session = assert_json_response(init_resp, "POST checkpoint/upload/init")
    upload_id = session["uploadId"]
    actual_chunk_size = int(session["chunkSizeBytes"])
    total_chunks = int(session["totalChunks"])
    received = set(int(i) for i in session.get("receivedChunks", []))

    with open(ckpt_path, "rb") as f:
        for idx in range(total_chunks):
            f.seek(idx * actual_chunk_size)
            chunk = f.read(actual_chunk_size)
            if idx in received:
                continue
            chunk_sha = hashlib.sha256(chunk).hexdigest()
            put_resp = requests.put(
                f"{base_url}/api/training/jobs/{job_id}/checkpoint/upload/{upload_id}/chunk/{idx}",
                data=chunk,
                headers=build_auth_headers(
                    token,
                    {
                        "Content-Type": "application/octet-stream",
                        "X-Medico-Chunk-Sha256": chunk_sha,
                    },
                ),
                timeout=120,
            )
            if put_resp.status_code >= 300:
                raise RuntimeError(f"Chunk {idx}/{total_chunks} upload failed (HTTP {put_resp.status_code}): {put_resp.text[:300]}")
            print(f"[Worker] Uploaded chunk {idx + 1}/{total_chunks} ({len(chunk)} B, sha256={chunk_sha[:10]}...)")

    fin_resp = requests.post(
        f"{base_url}/api/training/jobs/{job_id}/checkpoint/upload/{upload_id}/finalize",
        headers=build_auth_headers(token),
        timeout=120,
    )
    return assert_json_response(fin_resp, "POST checkpoint/upload/finalize")


def upload_checkpoint_bundle(
    base_url: str,
    job_id: str,
    ckpt_path: str,
    step: int,
    epoch: float,
    train_loss: float,
    val_loss: Optional[float],
    perplexity: Optional[float],
    token: Optional[str] = None,
    chunk_threshold_bytes: int = 4 * 1024 * 1024,
) -> Dict[str, Any]:
    digest = sha256_file(ckpt_path)
    total_bytes = os.path.getsize(ckpt_path)

    # Check server limits dynamically; default to resumable 4 MB chunks for anything above threshold.
    try:
        lim_resp = requests.get(
            f"{base_url}/api/workers/limits",
            headers=build_auth_headers(token),
            timeout=10,
        )
        if lim_resp.status_code == 200:
            lim = lim_resp.json()
            chunk_threshold_bytes = min(chunk_threshold_bytes, int(lim.get("recommendedChunkBytes", chunk_threshold_bytes)))
    except Exception:
        pass

    if total_bytes > chunk_threshold_bytes:
        body = upload_checkpoint_chunked(
            base_url=base_url,
            job_id=job_id,
            ckpt_path=ckpt_path,
            step=step,
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            perplexity=perplexity,
            digest=digest,
            chunk_size_bytes=chunk_threshold_bytes,
            token=token,
        )
        print(
            f"[Worker] Finalized chunked checkpoint step={step} size={total_bytes}B "
            f"server_sha256={body.get('serverComputedSha256', '')[:12]}... "
            f"verified={body.get('checksumVerifiedByServer')}"
        )
        return body

    with open(ckpt_path, "rb") as f:
        data = f.read()

    params = {
        "step": str(step),
        "epoch": str(round(epoch, 3)),
        "trainLoss": str(round(train_loss, 5)),
        "format": "pytorch_pt",
        "workerSha256": digest,
    }
    if val_loss is not None:
        params["valLoss"] = str(round(val_loss, 5))
    if perplexity is not None:
        params["perplexity"] = str(round(perplexity, 3))

    resp = requests.post(
        f"{base_url}/api/training/jobs/{job_id}/checkpoint/upload",
        params=params,
        data=data,
        headers=build_auth_headers(
            token,
            {
                "Content-Type": "application/octet-stream",
                "X-Medico-Worker-Sha256": digest,
            },
        ),
        timeout=120,
    )
    if resp.status_code >= 300:
        raise RuntimeError(f"Checkpoint upload failed (HTTP {resp.status_code}): {resp.text[:300]}")
    body = resp.json()
    print(
        f"[Worker] Uploaded verified checkpoint step={step} size={len(data)}B "
        f"server_sha256={body.get('serverComputedSha256', '')[:12]}... "
        f"verified={body.get('checksumVerifiedByServer')}"
    )
    return body


def run_training_job(
    base_url: str,
    worker_id: str,
    job: Dict[str, Any],
    out_dir: str = "./checkpoints",
    upload_optimizer: bool = False,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    os.makedirs(out_dir, exist_ok=True)
    job_id = job["id"]
    device_info = detect_device_info()
    device: torch.device = device_info["torchDevice"]
    device_type: str = device_info["deviceType"]

    # 1. Load & validate exact tokenizer from job bundle (no UTF-8 fallback!)
    tok_data = job.get("tokenizer")
    if not tok_data:
        report_job_failure(base_url, job_id, "Job bundle missing saved BPE tokenizer.", token=token)
        return
    try:
        tokenizer = MedicoTokenizer.from_dict(tok_data)
    except Exception as exc:
        report_job_failure(base_url, job_id, f"Invalid tokenizer bundle: {exc}", token=token)
        return

    # 2. Construct exact configured MedicoTransformer (no TinyCausalLM, no silent vocab resizing!)
    arch_data = job.get("architectureConfig")
    if not arch_data:
        report_job_failure(base_url, job_id, "Job bundle missing architectureConfig.", token=token)
        return
    try:
        cfg = MedicoConfig.from_dict(arch_data)
        compat = verify_tokenizer_model_compatibility(tokenizer, cfg.vocab_size, strict_exact=False)
        if not compat["compatible"]:
            raise ValueError("; ".join(compat["errors"]))
        for w in compat["warnings"]:
            print(f"[Worker WARN] {w}")
        errors = cfg.validate()
        if errors:
            raise ValueError("; ".join(errors))
        model = MedicoTransformer(cfg).to(device)
    except Exception as exc:
        report_job_failure(base_url, job_id, f"Architecture construction failed: {exc}", token=token)
        return

    hp = job.get("hyperparameters", {})
    total_steps = max(1, int(job.get("totalSteps", 20)))
    base_lr = float(hp.get("learningRate", 3e-4))
    batch_size = max(1, min(int(hp.get("batchSize", 4)), 64))
    grad_accum = max(1, min(int(hp.get("gradientAccumulation", 1)), 64))
    grad_clip = float(hp.get("gradientClip", 1.0))
    weight_decay = float(hp.get("weightDecay", 0.01))
    req_ctx = int(hp.get("contextLength", cfg.context_length))
    effective_ctx = min(req_ctx, cfg.context_length)
    ckpt_interval = max(1, int(hp.get("checkpointInterval", 10)))

    # 3. Fetch & tokenize REAL train + held-out validation splits
    ds_id = job["datasetId"]
    train_resp = requests.get(
        f"{base_url}/api/datasets/{ds_id}/export?split=train&format=jsonl",
        headers=build_auth_headers(token),
        timeout=30,
    )
    if train_resp.status_code != 200:
        report_job_failure(base_url, job_id, f"Failed to fetch train split: HTTP {train_resp.status_code} {train_resp.text[:200]}", token=token)
        return
    train_rows, train_invalid = parse_jsonl_rows(train_resp.text)
    if not train_rows:
        report_job_failure(base_url, job_id, "Training split is empty or malformed JSONL. Refusing to fabricate fallback data.", token=token)
        return

    train_encoded = encode_dataset_stream(train_rows, tokenizer, effective_ctx)
    train_token_list = train_encoded["tokens"]
    if len(train_token_list) < 16:
        report_job_failure(
            base_url, job_id,
            f"Training split yielded only {len(train_token_list)} BPE tokens (invalid rows={train_invalid}). Add more data.",
            token=token,
        )
        return

    # Adjust seq_len only downward if dataset tokens are smaller than configured contextLength (still >= 8)
    seq_len = min(effective_ctx, max(8, len(train_token_list) - 2))
    if len(train_token_list) < seq_len + 2:
        report_job_failure(
            base_url, job_id,
            f"Insufficient tokens ({len(train_token_list)}) for sequence length {seq_len}.",
            token=token,
        )
        return

    val_resp = requests.get(
        f"{base_url}/api/datasets/{ds_id}/export?split=val&format=jsonl",
        headers=build_auth_headers(token),
        timeout=30,
    )
    val_token_list: List[int] = []
    if val_resp.status_code == 200 and val_resp.text.strip():
        val_rows, _ = parse_jsonl_rows(val_resp.text)
        val_token_list = encode_dataset_stream(val_rows, tokenizer, effective_ctx)["tokens"]

    train_tokens = torch.tensor(train_token_list, dtype=torch.long)
    val_tokens = torch.tensor(val_token_list, dtype=torch.long)
    val_seq_len = min(seq_len, max(8, len(val_tokens) - 2)) if len(val_tokens) >= 10 else 0
    validation_available = val_seq_len >= 8

    # 4. Optimizer + AMP setup (CUDA only for AMP)
    opt_name = str(hp.get("optimizer", "AdamW"))
    if opt_name == "SGD":
        optimizer: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=base_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    req_mp = str(hp.get("mixedPrecision", "fp32")).lower()
    use_amp = device_type == "cuda" and req_mp in ("fp16", "bf16")
    amp_dtype = torch.bfloat16 if (use_amp and req_mp == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = make_grad_scaler(enabled=(use_amp and amp_dtype == torch.float16))

    # 5. Resume from verified checkpoint if requested
    start_step = 0
    tokens_processed = 0
    resume_url = job.get("resumeCheckpointUrl")
    if resume_url:
        try:
            full_resume_url = resume_url if resume_url.startswith("http") else f"{base_url}{resume_url}"
            r_resp = requests.get(full_resume_url, headers=build_auth_headers(token), timeout=120)
            r_resp.raise_for_status()
            resume_path = os.path.join(out_dir, f"{job_id}-resume.pt")
            with open(resume_path, "wb") as f:
                f.write(r_resp.content)
            state = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            if "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            start_step = int(state.get("step", 0))
            tokens_processed = int(state.get("tokens_processed", 0))
            print(f"[Worker] Resumed job {job_id} from checkpoint step={start_step}")
        except Exception as exc:
            report_job_failure(base_url, job_id, f"Failed to resume from checkpoint: {exc}", token=token)
            return

    print(
        f"[Worker] Training {cfg.name} ({model.count_parameters():,} params) on {device_type.upper()} "
        f"| seq_len={seq_len} batch={batch_size} accum={grad_accum} amp={amp_dtype if use_amp else 'fp32'} "
        f"| train_tokens={len(train_tokens)} val_tokens={len(val_tokens)} val_available={validation_available}"
    )

    t_start = time.time()
    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
    model.train()
    last_train_loss = 0.0
    last_val_loss: Optional[float] = None
    last_perplexity: Optional[float] = None
    last_uploaded_ckpt: Optional[Dict[str, Any]] = None
    peak_vram_gb = 0.0

    for step in range(start_step + 1, total_steps + 1):
        if check_job_cancelled(base_url, job_id, token=token):
            print(f"[Worker] Job {job_id} cancelled by control plane at step {step}.")
            return

        lr_now = compute_cosine_lr(base_lr, step, total_steps, warmup_steps=min(3, max(1, total_steps // 10)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss_accum = 0.0
        step_t0 = time.time()

        for _ in range(grad_accum):
            x, y = build_batch(train_tokens, seq_len, batch_size, device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(x, labels=y)
                    assert loss is not None
                    scaled_loss = loss / grad_accum
                scaler.scale(scaled_loss).backward()
            else:
                _, loss = model(x, labels=y)
                assert loss is not None
                scaled_loss = loss / grad_accum
                scaled_loss.backward()
            step_loss_accum += float(loss.item())
            tokens_processed += int(x.numel())

        if grad_clip > 0:
            if use_amp and amp_dtype == torch.float16:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        if use_amp and amp_dtype == torch.float16:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        last_train_loss = step_loss_accum / grad_accum
        step_dt = max(1e-4, time.time() - step_t0)
        step_tokens = batch_size * grad_accum * seq_len
        throughput = round(step_tokens / step_dt, 1)
        elapsed_sec = round(time.time() - t_start, 2)
        epoch = round(step / max(1, total_steps), 3)

        # Independent held-out validation loss (NEVER copy train loss!)
        if validation_available and (step == 1 or step == total_steps or step % ckpt_interval == 0):
            last_val_loss = evaluate_validation_loss(model, val_tokens, val_seq_len, min(batch_size, 4), device)
            if last_val_loss is not None:
                last_perplexity = round(math.exp(min(last_val_loss, 20.0)), 3)
        elif not validation_available:
            last_val_loss = None
            last_perplexity = None

        vram_gb = (
            round(torch.cuda.memory_allocated(0) / (1024 ** 3), 3)
            if device_type == "cuda"
            else 0.0
        )
        if device_type == "cuda":
            peak_vram_gb = max(peak_vram_gb, round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3))
        gpu_util_pct = query_gpu_utilization_pct() if device_type == "cuda" else 0

        metric_payload: Dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "trainLoss": round(last_train_loss, 5),
            "valLoss": round(last_val_loss, 5) if last_val_loss is not None else None,
            "perplexity": last_perplexity,
            "learningRate": lr_now,
            "gpuUtilPct": gpu_util_pct,
            "vramUsedGb": vram_gb,
            "tokensProcessed": tokens_processed,
            "throughputTokPerSec": throughput,
            "durationSec": elapsed_sec,
            "actualDevice": device_type,
            "validationAvailable": validation_available,
            "logMessage": (
                f"[{device_type.upper()}] step {step}/{total_steps} "
                f"train_loss={last_train_loss:.4f} "
                f"val_loss={f'{last_val_loss:.4f}' if last_val_loss is not None else 'n/a'} "
                f"ppl={f'{last_perplexity:.2f}' if last_perplexity is not None else 'n/a'} "
                f"vram={vram_gb:.2f}GB (peak={peak_vram_gb:.2f}GB) util={gpu_util_pct}% tok/s={throughput:.1f}"
            ),
        }
        requests.post(
            f"{base_url}/api/training/jobs/{job_id}/metrics",
            json=metric_payload,
            headers=build_auth_headers(token),
            timeout=15,
        )

        if step == total_steps or step % ckpt_interval == 0:
            ckpt_path = os.path.join(out_dir, f"{job_id}-step{step}.pt")
            upload_bundle = {
                "model_state_dict": model.state_dict(),
                "architecture_config": cfg.to_dict(),
                "tokenizer": tokenizer.to_dict(),
                "training_config": hp,
                "dataset_meta": {
                    "datasetId": ds_id,
                    "datasetVersion": job.get("datasetVersion"),
                    "trainTokens": len(train_tokens),
                    "valTokens": len(val_tokens),
                    "validationAvailable": validation_available,
                },
                "metrics": {
                    "step": step,
                    "epoch": epoch,
                    "trainLoss": last_train_loss,
                    "valLoss": last_val_loss,
                    "perplexity": last_perplexity,
                    "tokensProcessed": tokens_processed,
                    "durationSec": elapsed_sec,
                    "peakVramGb": peak_vram_gb,
                    "gpuUtilPct": gpu_util_pct,
                },
                "step": step,
                "tokens_processed": tokens_processed,
                "actual_device": device_type,
            }
            if upload_optimizer:
                upload_bundle["optimizer_state_dict"] = optimizer.state_dict()
            else:
                # Preserve full optimizer state locally for same-runtime resume without bloating HTTP upload 3x.
                full_local_path = os.path.join(out_dir, f"{job_id}-step{step}-full.pt")
                torch.save({**upload_bundle, "optimizer_state_dict": optimizer.state_dict()}, full_local_path)
            torch.save(upload_bundle, ckpt_path)
            size_mb = os.path.getsize(ckpt_path) / (1024 ** 2)
            if size_mb > 580:
                raise RuntimeError(
                    f"Checkpoint bundle ({size_mb:.1f} MB) exceeds the 580 MB upload safety limit. "
                    "Omit --upload-optimizer or use a smaller architecture/vocab_size."
                )
            upload_checkpoint_bundle(
                base_url=base_url,
                job_id=job_id,
                ckpt_path=ckpt_path,
                step=step,
                epoch=epoch,
                train_loss=last_train_loss,
                val_loss=last_val_loss,
                perplexity=last_perplexity,
                token=token,
            )
            last_uploaded_ckpt = {
                "path": ckpt_path,
                "sha256": sha256_file(ckpt_path),
                "sizeBytes": os.path.getsize(ckpt_path),
                "step": step,
                "trainLoss": last_train_loss,
                "valLoss": last_val_loss,
                "perplexity": last_perplexity,
                "tokensProcessed": tokens_processed,
                "durationSec": elapsed_sec,
                "peakVramGb": peak_vram_gb,
                "gpuUtilPct": gpu_util_pct,
            }

    total_duration = round(time.time() - t_start, 2)
    requests.post(
        f"{base_url}/api/training/jobs/{job_id}/complete",
        json={"actualDevice": device_type, "tokensProcessed": tokens_processed, "durationSec": total_duration},
        headers=build_auth_headers(token),
        timeout=15,
    )
    print(f"[Worker] Job {job_id} completed successfully on {device_type.upper()} in {total_duration}s (peak VRAM={peak_vram_gb:.2f} GB).")
    return last_uploaded_ckpt


def run_inference_request(
    base_url: str,
    req: Dict[str, Any],
    cache_dir: str = "./checkpoints",
    token: Optional[str] = None,
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    req_id = req["id"]
    ckpt_id = req["checkpointId"]
    device_info = detect_device_info()
    device: torch.device = device_info["torchDevice"]
    device_type: str = device_info["deviceType"]

    t0 = time.time()
    try:
        ckpt_url = f"{base_url}/api/artifacts/checkpoints/{ckpt_id}"
        ckpt_path = os.path.join(cache_dir, f"infer-{ckpt_id}.pt")
        if not os.path.exists(ckpt_path):
            resp = requests.get(ckpt_url, headers=build_auth_headers(token), timeout=120)
            resp.raise_for_status()
            with open(ckpt_path, "wb") as f:
                f.write(resp.content)

        bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
        tokenizer = MedicoTokenizer.from_dict(bundle["tokenizer"])
        cfg = MedicoConfig.from_dict(bundle["architecture_config"], tokenizer_vocab_size=tokenizer.vocab_size)
        model = MedicoTransformer(cfg).to(device)
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()

        prompt = str(req.get("prompt", ""))
        params = req.get("parameters", {})
        temperature = float(params.get("temperature", 0.8))
        top_k = int(params.get("topK", 40))
        top_p = float(params.get("topP", 0.9))
        max_new_tokens = max(1, min(int(params.get("maxNewTokens", 64)), cfg.context_length))

        prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if not prompt_ids:
            prompt_ids = [tokenizer.bos_id]
        prompt_ids = prompt_ids[-cfg.context_length :]
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        gen_t0 = time.time()
        output_tensor = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=tokenizer.eos_id,
        )
        gen_dt = max(1e-4, time.time() - gen_t0)
        new_ids = output_tensor[0, len(prompt_ids) :].tolist()
        output_text = tokenizer.decode(new_ids, skip_special_tokens=True)
        latency_ms = round((time.time() - t0) * 1000, 1)
        tok_per_sec = round(len(new_ids) / gen_dt, 2)

        requests.post(
            f"{base_url}/api/inference/requests/{req_id}/complete",
            json={
                "status": "completed",
                "outputText": output_text,
                "promptTokens": len(prompt_ids),
                "generatedTokens": len(new_ids),
                "tokensPerSec": tok_per_sec,
                "latencyMs": latency_ms,
                "actualDevice": device_type,
            },
            headers=build_auth_headers(token),
            timeout=20,
        )
        print(f"[Worker] Inference {req_id} done ({len(new_ids)} tok in {latency_ms}ms on {device_type.upper()})")
    except Exception as exc:
        print(f"[Worker] Inference {req_id} failed: {exc}", file=sys.stderr)
        requests.post(
            f"{base_url}/api/inference/requests/{req_id}/complete",
            json={"status": "failed", "errorMessage": str(exc)[:600], "actualDevice": device_type},
            headers=build_auth_headers(token),
            timeout=15,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="MEDICO AI Foundry Configurable PyTorch Worker")
    parser.add_argument("--url", default=os.environ.get("FOUNDRY_URL", "http://localhost:3000"))
    parser.add_argument("--token", default=os.environ.get("FOUNDRY_WORKER_TOKEN", ""), help="Bearer token for remote Foundry worker auth.")
    parser.add_argument("--name", default="Colab-PyTorch-Worker")
    parser.add_argument("--provider", choices=["colab", "remote_pytorch", "cloud_gpu", "local"], default="colab")
    parser.add_argument("--poll-seconds", type=int, default=6)
    parser.add_argument("--require-cuda", action="store_true", help="Fail explicitly if CUDA is unavailable.")
    parser.add_argument("--preflight-only", action="store_true", help="Run preflight checks and exit without polling.")
    parser.add_argument("--upload-optimizer", action="store_true", help="Include optimizer_state_dict in uploaded .pt bundle.")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    worker_token = args.token.strip() or None
    dev = detect_device_info()
    print(
        f"[Worker] Python={platform.python_version()} | PyTorch={torch.__version__} "
        f"| Device={dev['deviceType'].upper()} | GPU={dev['gpuModel']} | VRAM={dev['vramTotalGb']} GB | CUDA={dev['cudaVersion']}"
    )
    if args.require_cuda and dev["deviceType"] != "cuda":
        print(
            "[Worker] ERROR: --require-cuda specified but torch.cuda.is_available() is False.",
            file=sys.stderr,
        )
        sys.exit(2)

    if args.preflight_only:
        run_preflight(base_url, require_cuda=args.require_cuda)
        print("[Preflight] ALL CHECKS PASSED.")
        return

    reg_resp = requests.post(
        f"{base_url}/api/workers/register",
        json={
            "name": args.name,
            "provider": args.provider,
            "gpuModel": dev["gpuModel"],
            "deviceType": dev["deviceType"],
            "vramTotalGb": dev["vramTotalGb"],
            "pythonVersion": platform.python_version(),
            "torchVersion": torch.__version__,
            "cudaVersion": dev["cudaVersion"],
        },
        headers=build_auth_headers(worker_token),
        timeout=15,
    )
    worker_id = assert_json_response(reg_resp, "POST /api/workers/register")["id"]
    print(f"[Worker] Registered as {worker_id} | {dev['gpuModel']} ({dev['deviceType'].upper()}, {dev['vramTotalGb']} GB VRAM)")

    while True:
        try:
            vram_used = (
                round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
                if dev["deviceType"] == "cuda"
                else 0.0
            )
            gpu_util = query_gpu_utilization_pct() if dev["deviceType"] == "cuda" else 0
            requests.post(
                f"{base_url}/api/workers/{worker_id}/heartbeat",
                json={"vramUsedGb": vram_used, "gpuUtilizationPct": gpu_util, "status": "online"},
                headers=build_auth_headers(worker_token),
                timeout=10,
            )

            next_job_resp = requests.get(
                f"{base_url}/api/workers/{worker_id}/next-job",
                headers=build_auth_headers(worker_token),
                timeout=10,
            )
            if next_job_resp.status_code == 200:
                job = next_job_resp.json().get("job")
                if job:
                    run_training_job(base_url, worker_id, job, upload_optimizer=args.upload_optimizer, token=worker_token)
                    continue

            next_inf_resp = requests.get(
                f"{base_url}/api/workers/{worker_id}/next-inference",
                headers=build_auth_headers(worker_token),
                timeout=10,
            )
            if next_inf_resp.status_code == 200:
                inf_req = next_inf_resp.json().get("request")
                if inf_req:
                    run_inference_request(base_url, inf_req, token=worker_token)
                    continue
        except KeyboardInterrupt:
            print("\n[Worker] Shutting down.")
            break
        except Exception as exc:
            print(f"[Worker] Loop error: {exc}", file=sys.stderr)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
