from __future__ import annotations

import importlib
import itertools
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

GRANITE_MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"
GRANITE_REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
GRANITE_BLANK_ID = 0
GRANITE_NOSPEECH_ID = 1
GRANITE_MIN_SAMPLES_16K = 1120  # 70 ms minimum
GRANITE_MAX_SAMPLES_16K = 480_000  # 30 s maximum
GRANITE_BLOCK_SIZE = 128


def collapse_ctc_tokens(
    frame_token_ids: list[int], *, blank_id: int = GRANITE_BLANK_ID
) -> list[int]:
    """Greedy CTC collapse matching ParakeetTokenizer._decode: deduplicate runs, then drop blank."""
    deduped = [tok for tok, _ in itertools.groupby(frame_token_ids)]
    return [tok for tok in deduped if tok != blank_id]


def build_htk_mel_filterbank_f32(
    *,
    n_freqs: int = 257,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Exact HTK triangular mel filterbank (norm=None) matching torchaudio.functional.melscale_fbanks."""

    def _hz_to_mel_htk(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz_htk(
        mel: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)

    all_freqs = np.linspace(0.0, f_max, n_freqs, dtype=np.float64)
    m_pts = np.linspace(_hz_to_mel_htk(f_min), _hz_to_mel_htk(f_max), n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_htk(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    return fb.astype(np.float32)


class GraniteSpeech5CtcRecognizer:
    """Native PyTorch ROCm BF16 implementation of ibm-granite/granite-speech-5.0-470m-turboctc."""

    def __init__(
        self,
        *,
        checkpoint_dir: str | Path,
        device: str = "cuda",
        enable_compile: bool = False,
    ) -> None:
        torch: Any = importlib.import_module("torch")
        safetensors_torch: Any = importlib.import_module("safetensors.torch")
        tokenizers_mod: Any = importlib.import_module("tokenizers")

        self._torch = torch
        self._F = importlib.import_module("torch.nn.functional")
        self.model_id = GRANITE_MODEL_ID
        self.revision = GRANITE_REVISION
        self.device = device
        self.compiled = False

        ckpt_path = Path(checkpoint_dir)
        weights_file = ckpt_path / "model.safetensors"
        tokenizer_file = ckpt_path / "tokenizer.json"
        if not weights_file.is_file() or not tokenizer_file.is_file():
            raise FileNotFoundError(
                f"Granite checkpoint directory {ckpt_path} must contain model.safetensors and tokenizer.json"
            )

        self._tokenizer = tokenizers_mod.Tokenizer.from_file(str(tokenizer_file))
        raw_sd: dict[str, Any] = safetensors_torch.load_file(str(weights_file), device="cpu")
        self._weights: dict[str, Any] = {}
        for k, tensor in raw_sd.items():
            if k.endswith(".num_batches_tracked"):
                continue
            if ".conv.norm." in k:
                self._weights[k] = tensor.to(device=device, dtype=torch.float32).contiguous()
            else:
                self._weights[k] = tensor.to(device=device, dtype=torch.bfloat16).contiguous()

        self._mel_fb = torch.from_numpy(build_htk_mel_filterbank_f32()).to(
            device=device, dtype=torch.float32
        )
        self._hann_400 = torch.hann_window(400, periodic=True, device=device, dtype=torch.float32)

        self._encode_fn: Any = self._forward_encoder
        if enable_compile and hasattr(torch, "compile"):
            try:
                self._encode_fn = torch.compile(self._forward_encoder, dynamic=True)
                self.compiled = True
            except Exception as exc:
                LOGGER.warning("torch.compile skipped for Granite CTC (%s); using eager ROCm", exc)

    def warmup(self) -> None:
        silence_1s = b"\x00\x00" * 16000
        _ = self.transcribe_pcm16_16k(silence_1s)
        if self.device.startswith("cuda") and self._torch.cuda.is_available():
            self._torch.cuda.synchronize()

    def _extract_stacked_features(self, pcm16_16k: bytes) -> Any:
        torch = self._torch
        even = len(pcm16_16k) - (len(pcm16_16k) % 2)
        if even <= 0:
            samples_np = np.zeros(GRANITE_MIN_SAMPLES_16K, dtype=np.float32)
        else:
            samples_np = np.frombuffer(pcm16_16k[:even], dtype="<i2").astype(np.float32) / 32768.0
        if samples_np.shape[0] > GRANITE_MAX_SAMPLES_16K:
            samples_np = samples_np[:GRANITE_MAX_SAMPLES_16K]

        n_samples = int(samples_np.shape[0])
        l_eff = max(n_samples, GRANITE_MIN_SAMPLES_16K)
        mel_frames = l_eff // 160
        padded_mel_frames = 2 * ((mel_frames + 1) // 2)
        samples_needed = (padded_mel_frames - 1) * 160 + 1
        w_len = max(l_eff, samples_needed)

        wav = torch.zeros(w_len, device=self.device, dtype=torch.float32)
        if n_samples > 0:
            wav[:n_samples] = torch.from_numpy(samples_np).to(device=self.device)

        stft = torch.stft(
            wav,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self._hann_400,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)[:, :padded_mel_frames]  # [257, M]
        mel = torch.matmul(power.transpose(0, 1), self._mel_fb)  # [M, 80]
        logmel = torch.log10(torch.clamp(mel, min=1e-10))
        max_log = logmel.max()
        logmel = torch.maximum(logmel, max_log - 8.0)
        logmel = logmel * 0.25 + 1.0

        padded_lm = torch.cat([logmel[:1], logmel, logmel[-1:]], dim=0)
        delta = (padded_lm[2:] - padded_lm[:-2]) * 0.5
        frame_160 = torch.cat([logmel, delta], dim=-1)  # [M, 160]
        return frame_160.reshape(1, padded_mel_frames // 2, 320).to(torch.bfloat16)

    def _layer_norm(self, x: Any, prefix: str) -> Any:
        F = self._F
        w = self._weights[f"{prefix}.weight"]
        b = self._weights[f"{prefix}.bias"]
        return F.layer_norm(x.float(), (1024,), w.float(), b.float(), 1e-5).to(x.dtype)

    def _linear(self, x: Any, prefix: str, *, has_bias: bool = True) -> Any:
        F = self._F
        w = self._weights[f"{prefix}.weight"]
        b = self._weights[f"{prefix}.bias"] if has_bias else None
        return F.linear(x, w, b)

    def _feed_forward(self, x: Any, prefix: str) -> Any:
        F = self._F
        h = self._linear(x, f"{prefix}.linear1")
        h = F.silu(h)
        return self._linear(h, f"{prefix}.linear2")

    def _block_self_attention(self, x: Any, prefix: str) -> Any:
        torch = self._torch
        bsz, seq_len, _ = x.shape
        block = GRANITE_BLOCK_SIZE
        n_blocks = max(1, (seq_len + block - 1) // block)
        b_len = seq_len if n_blocks == 1 else block
        padded_len = n_blocks * b_len

        if padded_len > seq_len:
            pad = torch.zeros(
                (bsz, padded_len - seq_len, 1024),
                device=x.device,
                dtype=x.dtype,
            )
            x_pad = torch.cat([x, pad], dim=1)
        else:
            x_pad = x

        q = self._linear(x_pad, f"{prefix}.q_proj", has_bias=False)
        k = self._linear(x_pad, f"{prefix}.k_proj", has_bias=False)
        v = self._linear(x_pad, f"{prefix}.v_proj", has_bias=False)

        # [B, n_blocks, b_len, 8, 128] -> [B, n_blocks, 8, b_len, 128]
        q = q.view(bsz, n_blocks, b_len, 8, 128).permute(0, 1, 3, 2, 4)
        k = k.view(bsz, n_blocks, b_len, 8, 128).permute(0, 1, 3, 2, 4)
        v = v.view(bsz, n_blocks, b_len, 8, 128).permute(0, 1, 3, 2, 4)

        pos = torch.arange(b_len, device=x.device, dtype=torch.long)
        rel_idx = 512 + torch.clamp(pos[:, None] - pos[None, :], -block, block)
        rel_emb = self._weights[f"{prefix}.rel_pos_emb.weight"][rel_idx]  # [b_len, b_len, 128]

        scale = 128.0**-0.5
        qk = torch.matmul(q, k.transpose(-1, -2))
        q_rel = torch.einsum("bnhtd,tsd->bnhts", q, rel_emb)
        scores = (qk.float() + q_rel.float()) * scale

        if padded_len > seq_len:
            global_idx = torch.arange(padded_len, device=x.device).view(1, n_blocks, 1, 1, b_len)
            valid_keys = global_idx < seq_len
            scores = scores.masked_fill(~valid_keys, -1e9)

        probs = torch.softmax(scores, dim=-1).to(x.dtype)
        ctx = torch.matmul(probs, v)  # [B, n_blocks, 8, b_len, 128]
        ctx = ctx.permute(0, 1, 3, 2, 4).contiguous().view(bsz, padded_len, 1024)[:, :seq_len, :]
        return self._linear(ctx, f"{prefix}.o_proj", has_bias=True)

    def _conv_module(self, x: Any, prefix: str, *, stride: int) -> Any:
        torch = self._torch
        F = self._F
        h = self._linear(x, f"{prefix}.pointwise_lin1")  # [B, L, 4096]
        a, b = h.chunk(2, dim=-1)
        gated = a * torch.sigmoid(b.float()).to(a.dtype)  # [B, L, 2048]
        conv_in = gated.transpose(1, 2).contiguous()  # [B, 2048, L]
        dw_w = self._weights[f"{prefix}.depthwise_conv.weight"]
        conv_out = F.conv1d(conv_in, dw_w, bias=None, stride=stride, padding=3, groups=2048)

        bn_out = F.batch_norm(
            conv_out.float(),
            self._weights[f"{prefix}.norm.running_mean"],
            self._weights[f"{prefix}.norm.running_var"],
            self._weights[f"{prefix}.norm.weight"],
            self._weights[f"{prefix}.norm.bias"],
            training=False,
            momentum=0.1,
            eps=1e-5,
        ).to(x.dtype)
        act = F.silu(bn_out).transpose(1, 2).contiguous()
        return self._linear(act, f"{prefix}.pointwise_lin2")

    def _forward_encoder(self, stacked_320: Any) -> Any:
        torch = self._torch
        x = self._linear(stacked_320, "encoder.input_linear")
        for idx in range(16):
            lp = f"encoder.layers.{idx}"
            ff1_out = self._feed_forward(
                self._layer_norm(x, f"{lp}.norm_feed_forward1"), f"{lp}.feed_forward1"
            )
            x = (x + (0.5 * ff1_out)).to(torch.bfloat16)

            attn_out = self._block_self_attention(
                self._layer_norm(x, f"{lp}.norm_self_att"),
                f"{lp}.self_attn",
            )
            x = (x + attn_out).to(torch.bfloat16)

            stride = 2 if idx in {0, 1} else 1
            conv_out = self._conv_module(
                self._layer_norm(x, f"{lp}.norm_conv"),
                f"{lp}.conv",
                stride=stride,
            )
            if stride == 2:
                l_pool = x.shape[1] // 2
                pooled = (0.5 * (x[:, 0 : 2 * l_pool : 2, :] + x[:, 1 : 2 * l_pool : 2, :])).to(
                    torch.bfloat16
                )
                x = (pooled + conv_out[:, :l_pool, :]).to(torch.bfloat16)
            else:
                x = (x + conv_out).to(torch.bfloat16)

            ff2_out = self._feed_forward(
                self._layer_norm(x, f"{lp}.norm_feed_forward2"), f"{lp}.feed_forward2"
            )
            x = (x + (0.5 * ff2_out)).to(torch.bfloat16)
            x = self._layer_norm(x, f"{lp}.norm_out")

            if idx == 7:
                mid_logits = self._linear(x, "encoder.out")
                mid_probs = torch.softmax(mid_logits.float(), dim=-1).to(torch.bfloat16)
                x = (x + self._linear(mid_probs, "encoder.out_mid")).to(torch.bfloat16)

        return self._linear(x, "encoder.out")

    def transcribe_pcm16_16k(self, pcm16_16k: bytes) -> str:
        torch = self._torch
        with torch.inference_mode():
            feats = self._extract_stacked_features(pcm16_16k)
            logits = self._encode_fn(feats)
            frame_ids: list[int] = logits.argmax(dim=-1)[0].tolist()
        collapsed = collapse_ctc_tokens(frame_ids)
        if not collapsed or collapsed == [GRANITE_NOSPEECH_ID]:
            return ""
        decoded: str = self._tokenizer.decode(collapsed, skip_special_tokens=True)
        return decoded.strip()
