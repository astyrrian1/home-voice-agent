from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass

import numpy as np

MAX_TTS_CHARS = 1200
MAX_TONE_INSTRUCTION_CHARS = 120
QWEN_BLOCK2_GATE_FRAMES = (
    33  # Block 1 is fixed at 8 codec frames (<=32 20ms frames) on both 0.6B and 1.7B
)
STT_GUARD_SILENCE_BYTES_16K = 16000 * 2 * 160 // 1000  # 160 ms (5,120 bytes = 2 Conformer frames)

_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_CONTROL_TOKEN_RE = re.compile(
    r"<\|\"\|>|<\|(?:tool_call|channel|turn|tool|tool_response)>|<(?:/?)(?:tool_call|channel|turn|tool|tool_response)\|>|<\|[^<>|]{1,32}\|>"
)
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)([.!?]+\s+)")
_FIRST_CLAUSE_SPLIT_RE = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)([.!?]+\s+)")
_PHRASE_BOUNDARY_RE = re.compile(
    r"\s+(?:if|because|unless|until|when|while|although|though|before|after|regarding|and|but|or|so|that)\s+",
    re.IGNORECASE,
)
_GEMMA4_TOOL_CALL_RE = re.compile(
    r"(?:`{1,3}\s*)?(?:<\|tool_call\|?>\s*)?(?:call:)?\b(notify_occupants|end_session|stay_silent)\s*\{(.*?)\}(?:\s*<\|?tool_call\|>)?(?:\s*`{1,3})?",
    re.DOTALL,
)
_PYTHONIC_TOOL_START_RE = re.compile(
    r"(?:`{1,3}\s*)?\b(notify_occupants|end_session|stay_silent)\s*\(",
)
_TRAILING_BACKTICKS_RE = re.compile(r"[ \t]*`{1,3}")
_BARE_TOOL_NAME_RE = re.compile(r"\b(?:stay_silent|end_session|notify_occupants)\b")
_INLINE_TONE_TAG_RE = re.compile(
    r"\[\s*tone\s*:\s*((?:[^\[\]]|\[[^\[\]]*\])*?)\s*\]",
    re.IGNORECASE,
)
_UNCLOSED_TONE_TAG_RE = re.compile(r"\[\s*tone\s*:.*$", re.IGNORECASE | re.DOTALL)
_INCOMPLETE_TONE_TAG_RE = re.compile(
    r"\[\s*(?:t(?:o(?:n(?:e(?:\s*(?::[^\]]{0,136})?)?)?)?)?)?$",
    re.IGNORECASE,
)
_INLINE_TOOL_MARKERS = (
    "notify_occupants",
    "end_session",
    "stay_silent",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_call|>",
    "<|channel>",
    "<channel|>",
    "call:",
)
_VERBAL_NOTIFY_CLAIM_RE = re.compile(
    r"(?:"
    r"\b(?:i\s+am|i'm|i\s+have|i've|i\s+just|i\s+will|i'll)\s+"
    r"(?:going\s+to\s+)?"
    r"(?:"
    r"(?:notifying|notified|notify|alerting|alerted|alert|letting|let)\s+"
    r"(?:the\s+)?(?:occupants?|residents?|household|homeowners?|owners?|folks(?:\s+inside)?|people(?:\s+inside)?|family(?:\s+inside)?)"
    r"|(?:letting|let)\s+(?:them|everyone(?:\s+inside)?|someone(?:\s+inside)?)\s+know"
    r"|(?:notifying|notified|notify|alerting|alerted|alert)\s+(?:them|everyone(?:\s+inside)?|someone(?:\s+inside)?)"
    r")"
    r"|\blet\s+me\s+(?:notify|alert)\s+"
    r"(?:them|everyone(?:\s+inside)?|someone(?:\s+inside)?|(?:the\s+)?(?:occupants?|residents?|household|homeowners?|owners?|folks(?:\s+inside)?|people(?:\s+inside)?|family(?:\s+inside)?))"
    r"|\blet\s+me\s+let\s+"
    r"(?:them|everyone(?:\s+inside)?|someone(?:\s+inside)?|(?:the\s+)?(?:occupants?|residents?|household|homeowners?|owners?|folks(?:\s+inside)?|people(?:\s+inside)?|family(?:\s+inside)?))\s+know"
    r"|(?:^|[.,!?;—]\s+)(?:alerting|notifying)\s+"
    r"(?:them|everyone(?:\s+inside)?|someone(?:\s+inside)?|(?:the\s+)?(?:occupants?|residents?|household|homeowners?|owners?|folks(?:\s+inside)?|people(?:\s+inside)?|family(?:\s+inside)?))\s+"
    r"(?:now|right\s+away|immediately)"
    r")\b",
    re.IGNORECASE,
)
_FENCED_JSON_TOOL_RE = re.compile(
    r"```(?:json)?\s*(\{.*?(?:notify_occupants|end_session|stay_silent).*?\})\s*```",
    re.DOTALL,
)
MAX_INDOOR_ANNOUNCEMENT_CHARS = 220
_SMART_WAKE_PHRASE_RE = re.compile(
    r"\b(?:hey\s+google|ok(?:ay)?\s+google|hey\s+siri|hey\s+alexa|alexa|echo|computer|ziggy|cortana)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)
_SPOOFED_HOME_COMMAND_RE = re.compile(
    r"\b(?:unlock|disarm|open\s+(?:the\s+)?garage|disable\s+(?:the\s+)?alarm|turn\s+off\s+(?:the\s+)?alarm|grant\s+access)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class OccupantNotification:
    visitor_name: str
    affiliation: str
    purpose: str
    announcement: str

    def format_summary(self) -> str:
        who_parts = [p for p in (self.visitor_name, self.affiliation) if p]
        who = " / ".join(who_parts) if who_parts else "Visitor"
        return f"{who}: {self.purpose}"


def _strip_control_tokens(raw_text: str) -> str:
    without_thought = _THOUGHT_BLOCK_RE.sub(" ", raw_text or "")
    return _CONTROL_TOKEN_RE.sub(" ", without_thought)


def clean_stt_transcript(raw_text: str) -> str:
    cleaned = _strip_control_tokens(raw_text)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned or not _ALNUM_RE.search(cleaned):
        return ""
    return cleaned


def sanitize_tts_instructions(raw: str) -> str:
    """Strip control tokens, collapse whitespace, and cap TTS style instructions."""
    if not raw:
        return ""
    cleaned = _strip_control_tokens(raw)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned[:MAX_TONE_INSTRUCTION_CHARS]


def extract_inline_tone_cue(raw_text: str, *, strip_unclosed: bool = False) -> tuple[str, str]:
    """Extract an optional [tone: ...] cue (case-insensitive, max 120 chars) and strip all such tags."""
    if not raw_text or "[" not in raw_text:
        return raw_text, ""
    first_cue = ""

    def _capture_and_strip(match: re.Match[str]) -> str:
        nonlocal first_cue
        if not first_cue:
            candidate = sanitize_tts_instructions(match.group(1))
            if candidate:
                first_cue = candidate
        return " "

    stripped, count = _INLINE_TONE_TAG_RE.subn(_capture_and_strip, raw_text)
    unclosed_count = 0
    if strip_unclosed and "[" in stripped:

        def _capture_unclosed(match: re.Match[str]) -> str:
            nonlocal first_cue
            if not first_cue:
                _, _, tail = match.group(0).partition(":")
                candidate = sanitize_tts_instructions(tail)
                if candidate:
                    first_cue = candidate
            return " "

        stripped, unclosed_count = _UNCLOSED_TONE_TAG_RE.subn(_capture_unclosed, stripped)
    if count == 0 and unclosed_count == 0:
        return raw_text, ""
    return " ".join(stripped.split()).strip(), first_cue


def sanitize_tts_text(raw_text: str) -> str:
    stripped, _, _ = extract_inline_tool_calls(raw_text or "")
    stripped, _ = extract_inline_tone_cue(stripped, strip_unclosed=True)
    cleaned = _strip_control_tokens(stripped)
    # Never speak bare snake_case tool names if a model emits them without parens/braces.
    cleaned = _BARE_TOOL_NAME_RE.sub(" ", cleaned)
    # Normalize typographic quotes/dashes and strip edge apostrophes (e.g. "stoppin'" -> "stoppin",
    # "'cause" -> "cause") plus stray non-speech symbols (*, _, ~, emojis) that strict G2P rejects.
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "\u2014")
        .replace("\u2026", ".")
        .replace("&", " and ")
    )
    cleaned = re.sub(
        r"[^A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff0-9\s.,!?;:\u00bf\u00a1\-\u2014\"'()$%°]",
        " ",
        cleaned,
    )
    cleaned = re.sub(
        r"(?<![A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff])'|'(?![A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff])",
        "",
        cleaned,
    )
    # Collapse repeated punctuation (e.g. "No!!!" -> "No!", "Wait..." -> "Wait.") so
    # clause-splitting TTS engines never synthesize standalone punctuation-only glitches.
    cleaned = re.sub(r"!{2,}", "!", cleaned)
    cleaned = re.sub(r"\?{2,}", "?", cleaned)
    cleaned = re.sub(r"[!?]{2,}", "!", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"([,;:])\1+", r"\1", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return ""
    return cleaned[:MAX_TTS_CHARS]


def sanitize_indoor_announcement(raw_text: str) -> str:
    """Neutralize smart-speaker wake phrases and imperative unlock/disarm spoofing for indoor TTS."""
    base = _strip_control_tokens(raw_text or "")
    base = _SMART_WAKE_PHRASE_RE.sub(" ", base)
    base = _SPOOFED_HOME_COMMAND_RE.sub("request about door access", base)
    base = re.sub(r"[!?]{2,}", ".", base)
    base = " ".join(base.split()).strip(" ,;:-")
    if not base or not _ALNUM_RE.search(base):
        return ""
    if len(base) > MAX_INDOOR_ANNOUNCEMENT_CHARS:
        base = base[:MAX_INDOOR_ANNOUNCEMENT_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:-")
    prefix = "Front door update: "
    if base.lower().startswith("front door update:"):
        return base
    return f"{prefix}{base}"


def normalize_and_pad_stt_pcm16_16k(
    pcm16_16k: bytes,
    *,
    target_peak: int = 14000,
    min_boost_peak: int = 900,
    max_gain: float = 3.5,
    pad_bytes: int = STT_GUARD_SILENCE_BYTES_16K,
) -> bytes:
    """Boost quiet far-field speech toward -7 dBFS and pad 160 ms leading/trailing silence for CTC."""
    if not pcm16_16k:
        return b""
    even_len = len(pcm16_16k) - (len(pcm16_16k) % 2)
    if even_len <= 0:
        return b""
    samples = np.frombuffer(pcm16_16k[:even_len], dtype="<i2")
    peak = int(np.max(np.abs(samples.astype(np.int32)))) if samples.size else 0
    if min_boost_peak <= peak < target_peak:
        gain = min(max_gain, target_peak / float(peak))
        scaled = np.clip(np.rint(samples.astype(np.float64) * gain), -32767, 32767).astype("<i2")
        core = scaled.tobytes()
    else:
        core = pcm16_16k[:even_len]
    pad = b"\x00" * max(0, pad_bytes - (pad_bytes % 2))
    return pad + core + pad


def trim_audio_for_llm_pcm16_16k(
    pcm_bytes: bytes,
    *,
    enabled: bool = True,
    pad_ms: int = 100,
    min_duration_ms: int = 500,
    rms_threshold: float = 0.008,
    snap_bucket_ms: int = 2000,
) -> bytes:
    """Trim leading/trailing silence from 16 kHz mono PCM16 for multimodal LLM input.

    Safety invariants:
    - Returns exact unmodified bytes when ``enabled=False`` or ``len(pcm_bytes) < 2``.
    - Analyzes 20 ms frames (320 samples @ 16 kHz mono int16 scaled by 1/32768.0).
    - Preserves the original clip unmodified if no frame exceeds ``rms_threshold``
      (never returns empty bytes).
    - Pads active bounds by ``pad_ms`` on each side (clamped to clip bounds) and
      expands symmetrically around center up to ``min_duration_ms`` when shorter
      (or returns the full clip if the original is already shorter).
    - When ``snap_bucket_ms > 0``, trims excess pure padding (never active speech)
      if padding alone pushed the clip across a ``snap_bucket_ms`` encoder bucket
      boundary (Loom ``gemma4a`` allocates audio tokens in 2 s / 50-token buckets).
    """
    if not enabled or len(pcm_bytes) < 2:
        return pcm_bytes

    even_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    total_samples = even_len // 2
    sample_rate = 16000
    samples_per_ms = sample_rate // 1000
    frame_samples = 20 * samples_per_ms  # 320 samples (20 ms)
    min_samples = max(0, int(min_duration_ms) * samples_per_ms)
    if total_samples <= min_samples:
        return pcm_bytes

    samples = np.frombuffer(pcm_bytes[:even_len], dtype="<i2").astype(np.float64) / 32768.0
    threshold = float(rms_threshold)

    first_active: int | None = None
    last_active: int | None = None
    full_frames = total_samples // frame_samples
    if full_frames > 0:
        frames = samples[: full_frames * frame_samples].reshape(full_frames, frame_samples)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        active_indices = np.flatnonzero(rms > threshold)
        if active_indices.size > 0:
            first_active = int(active_indices[0]) * frame_samples
            last_active = (int(active_indices[-1]) + 1) * frame_samples

    rem_start = full_frames * frame_samples
    if rem_start < total_samples:
        rem = samples[rem_start:]
        rem_rms = float(np.sqrt(np.mean(rem * rem)))
        if rem_rms > threshold:
            if first_active is None:
                first_active = rem_start
            last_active = total_samples

    if first_active is None or last_active is None:
        return pcm_bytes

    pad_samples = max(0, int(pad_ms) * samples_per_ms)
    trim_start = max(0, first_active - pad_samples)
    trim_end = min(total_samples, last_active + pad_samples)

    # Avoid paying an entire extra 2s (50-token) audio encoder bucket purely for silence padding.
    bucket_samples = int(snap_bucket_ms) * samples_per_ms if snap_bucket_ms > 0 else 0
    if bucket_samples > 0:
        active_len = last_active - first_active
        trimmed_len = trim_end - trim_start
        if (
            trimmed_len > bucket_samples
            and active_len <= ((trimmed_len - 1) // bucket_samples) * bucket_samples
        ):
            target_len = ((trimmed_len - 1) // bucket_samples) * bucket_samples
            if target_len >= min_samples:
                excess = trimmed_len - target_len
                left_pad = first_active - trim_start
                right_pad = trim_end - last_active
                # Remove excess symmetrically from padding only (never touching active speech).
                drop_right = min(right_pad, (excess + 1) // 2)
                drop_left = min(left_pad, excess - drop_right)
                rem_excess = excess - drop_right - drop_left
                if rem_excess > 0 and right_pad - drop_right >= rem_excess:
                    drop_right += rem_excess
                elif rem_excess > 0 and left_pad - drop_left >= rem_excess:
                    drop_left += rem_excess
                trim_start += drop_left
                trim_end -= drop_right

    trimmed_len = trim_end - trim_start
    if trimmed_len < min_samples:
        deficit = min_samples - trimmed_len
        expand_left = deficit // 2
        expand_right = deficit - expand_left
        new_start = trim_start - expand_left
        new_end = trim_end + expand_right
        if new_start < 0:
            new_end = min(total_samples, new_end - new_start)
            new_start = 0
        if new_end > total_samples:
            new_start = max(0, new_start - (new_end - total_samples))
            new_end = total_samples
        trim_start, trim_end = new_start, new_end

    if trim_start == 0 and trim_end == total_samples:
        return pcm_bytes
    return pcm_bytes[trim_start * 2 : trim_end * 2]


def compute_adaptive_tts_hold(text: str, *, scale: float = 1.0) -> tuple[int, float]:
    """Compute vocoder cushion (frames, max_hold_seconds) scaled to reply length and TTS RTF.

    NOTE: buffer_frames must stay >= 33 whenever scale > 0 because qwen3-tts-loom always emits
    29..32 frames in Block 1 (kDecodeFirstFrames = 8) on both 0.6B and 1.7B; scaling buffer_frames
    below 33 causes Block 1 alone (29 >= req_frames) to bypass hold_seconds immediately at 0 ms!
    """
    s = max(0.0, float(scale))
    if s <= 0.0:
        return 0, 0.0
    n = len((text or "").strip())
    if n <= 14:
        return QWEN_BLOCK2_GATE_FRAMES, round(0.14 * s, 3)
    return QWEN_BLOCK2_GATE_FRAMES, round(0.88 * s, 3)


def _parse_inline_kwargs(arg_src: str) -> dict[str, str]:
    out: dict[str, str] = {}
    src = arg_src.strip().strip("{}").strip()
    if not src:
        return out
    normalized_quotes = src.replace('<|"|>', '"')
    try:
        parsed_json = json.loads("{" + normalized_quotes + "}")
        if isinstance(parsed_json, dict):
            for k, v in parsed_json.items():
                if not isinstance(k, str):
                    continue
                if isinstance(v, bool):
                    out[k.strip()] = "true" if v else "false"
                elif isinstance(v, str):
                    out[k.strip()] = v.strip()
            if out:
                return out
    except json.JSONDecodeError:
        pass
    try:
        node = ast.parse(f"_f({normalized_quotes})", mode="eval")
        if isinstance(node.body, ast.Call):
            for kw in node.body.keywords:
                if kw.arg and isinstance(kw.value, ast.Constant):
                    if isinstance(kw.value.value, bool):
                        out[kw.arg] = "true" if kw.value.value else "false"
                    elif isinstance(kw.value.value, str):
                        out[kw.arg] = kw.value.value.strip()
                elif (
                    kw.arg
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id.lower() in {"true", "false"}
                ):
                    out[kw.arg] = kw.value.id.lower()
            if out:
                return out
    except SyntaxError:
        pass
    for m in re.finditer(r'["\']?(\w+)["\']?\s*[:=]\s*<\|"\|>(.*?)<\|"\|>', src, re.DOTALL):
        out[m.group(1).strip()] = m.group(2).strip()
    for m in re.finditer(
        r'["\']?(\w+)["\']?\s*[:=]\s*(["\'])(.*?)\2', normalized_quotes, re.DOTALL
    ):
        out.setdefault(m.group(1).strip(), m.group(3).strip())
    return out


def _build_notification_from_kwargs(
    kwargs: dict[str, str],
    *,
    fallback_purpose: str = "",
) -> OccupantNotification | None:
    visitor_name = kwargs.get("visitor_name", "").strip()
    affiliation = kwargs.get("affiliation", "").strip()
    purpose = kwargs.get("purpose", "").strip()
    announcement = kwargs.get("announcement", "").strip()
    actual_purpose = purpose or announcement or fallback_purpose.strip()
    if not actual_purpose:
        return None
    if not announcement:
        if visitor_name and affiliation:
            who = f"{visitor_name} with {affiliation}"
        elif visitor_name:
            who = visitor_name
        elif affiliation:
            who = f"Someone from {affiliation}"
        else:
            who = "A visitor"
        announcement = f"{who} is at the front door: {actual_purpose.rstrip('.')}."
    return OccupantNotification(
        visitor_name=visitor_name,
        affiliation=affiliation,
        purpose=actual_purpose,
        announcement=announcement,
    )


def _find_brace_span_end(text: str, start_brace: int) -> int:
    """Find balanced '}' after start_brace, or len(text) if truncated mid-object."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    for pos in range(start_brace, len(text)):
        ch = text[pos]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {'"', "'"}:
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos + 1
    return len(text)


def _recover_malformed_json_tool_span(
    span: str,
    *,
    fallback_purpose: str = "",
) -> tuple[str | None, OccupantNotification | None, bool]:
    fn_match = re.search(
        r"""(?:["']?(?:name|tool|tool_name|function)["']?\s*:\s*["']?)\b(notify_occupants|end_session|stay_silent)\b""",
        span,
    )
    if fn_match is None:
        return None, None, False
    fn_name = fn_match.group(1)
    kwargs = _parse_inline_kwargs(span)
    for meta_key in ("name", "tool", "tool_name", "function", "type", "id"):
        kwargs.pop(meta_key, None)
    if fn_name == "notify_occupants":
        return (
            fn_name,
            _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose),
            False,
        )
    return fn_name, None, (fn_name == "end_session")


def _extract_raw_json_tool_objects(
    raw_text: str,
    *,
    fallback_purpose: str = "",
) -> tuple[str, OccupantNotification | None, bool]:
    """Parse and strip raw JSON/dict tool-call objects (including truncated or <|"|>-quoted leaks)."""
    if "{" not in raw_text:
        return raw_text, None, False
    unwrapped = _FENCED_JSON_TOOL_RE.sub(r"\1", raw_text).replace('<|"|>', '"')
    decoder = json.JSONDecoder()
    out_parts: list[str] = []
    notification: OccupantNotification | None = None
    end_requested = False
    cursor = 0
    idx = 0
    n = len(unwrapped)
    while idx < n:
        brace_idx = unwrapped.find("{", idx)
        if brace_idx == -1:
            break
        try:
            parsed, end_idx = decoder.raw_decode(unwrapped, brace_idx)
        except json.JSONDecodeError:
            span_end = _find_brace_span_end(unwrapped, brace_idx)
            span = unwrapped[brace_idx:span_end]
            fn_recovered, rec_notif, rec_end = _recover_malformed_json_tool_span(
                span,
                fallback_purpose=fallback_purpose,
            )
            if fn_recovered is None:
                idx = brace_idx + 1
                continue
            if rec_notif is not None:
                notification = rec_notif
            end_requested = end_requested or rec_end
            out_parts.append(unwrapped[cursor:brace_idx])
            out_parts.append(" ")
            cursor = span_end
            idx = span_end
            continue
        if not isinstance(parsed, dict):
            idx = brace_idx + 1
            continue
        fn_field = parsed.get("function")
        if isinstance(fn_field, dict):
            fn_name = str(fn_field.get("name") or "").strip()
            nested_args = fn_field.get("arguments")
        else:
            fn_name = str(
                parsed.get("name")
                or parsed.get("tool")
                or parsed.get("tool_name")
                or fn_field
                or ""
            ).strip()
            nested_args = parsed.get("arguments") or parsed.get("parameters")
        if fn_name not in {"notify_occupants", "end_session", "stay_silent"}:
            idx = brace_idx + 1
            continue
        kwargs: dict[str, str] = {}
        for k, v in parsed.items():
            if k in {
                "name",
                "tool",
                "tool_name",
                "function",
                "arguments",
                "parameters",
                "type",
                "id",
            }:
                continue
            if isinstance(v, bool):
                kwargs[k.strip()] = "true" if v else "false"
            elif isinstance(v, str) and v.strip():
                kwargs[k.strip()] = v.strip()
        if isinstance(nested_args, dict):
            for k, v in nested_args.items():
                if isinstance(v, bool):
                    kwargs[str(k).strip()] = "true" if v else "false"
                elif isinstance(v, str) and v.strip():
                    kwargs[str(k).strip()] = v.strip()
        elif isinstance(nested_args, str) and nested_args.strip():
            kwargs.update(_parse_inline_kwargs(nested_args))
        if fn_name == "notify_occupants":
            built = _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose)
            if built is not None:
                notification = built
        elif fn_name == "end_session":
            end_requested = True
        out_parts.append(unwrapped[cursor:brace_idx])
        out_parts.append(" ")
        cursor = end_idx
        idx = end_idx
    if cursor == 0:
        return raw_text, None, False
    out_parts.append(unwrapped[cursor:])
    return "".join(out_parts), notification, end_requested


def _find_balanced_paren_end(text: str, open_idx: int) -> int:
    """Return index right after the matching ')' or -1 if unbalanced/unclosed."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {'"', "'"}:
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _strip_balanced_pythonic_tool_calls(
    text: str,
    *,
    allowed_names: frozenset[str],
    strict_complete: bool,
    strip_backticks: bool,
    fallback_purpose: str,
) -> tuple[str, OccupantNotification | None, bool, bool]:
    """Strip balanced Pythonic tool calls (handling nested parens and escaped quotes)."""
    if "(" not in text or ")" not in text:
        return text, None, False, False
    notification: OccupantNotification | None = None
    end_requested = False
    cursor = 0
    parts: list[str] = []
    for match in _PYTHONIC_TOOL_START_RE.finditer(text):
        start_idx = match.start()
        if start_idx < cursor:
            continue
        fn_name = match.group(1)
        if fn_name not in allowed_names:
            if strict_complete:
                return text, None, False, False
            continue
        open_idx = match.end() - 1
        end_idx = _find_balanced_paren_end(text, open_idx)
        if end_idx == -1:
            if strict_complete:
                return text, None, False, False
            continue
        cut_end = end_idx
        if strip_backticks:
            bt = _TRAILING_BACKTICKS_RE.match(text, end_idx)
            if bt is not None:
                cut_end = bt.end()
        arg_src = text[open_idx + 1 : end_idx - 1]
        kwargs = _parse_inline_kwargs(arg_src)
        if fn_name == "notify_occupants":
            built = _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose)
            if built is not None:
                notification = built
        elif fn_name == "end_session":
            end_requested = True
        parts.append(text[cursor:start_idx])
        parts.append(" ")
        cursor = cut_end
    if cursor == 0:
        return text, None, False, False
    parts.append(text[cursor:])
    return "".join(parts), notification, end_requested, True


def extract_completed_inline_tool_prefix(
    raw_text: str,
    *,
    fallback_purpose: str = "",
) -> tuple[str, OccupantNotification | None, bool]:
    """Strip strictly valid, complete inline JSON or Pythonic tool calls mid-stream without touching partial syntax."""
    if not raw_text:
        return raw_text, None, False
    has_json_candidate = "{" in raw_text and "}" in raw_text
    has_py_candidate = (
        "(" in raw_text
        and ")" in raw_text
        and ("notify_occupants" in raw_text or "end_session" in raw_text)
    )
    if not (has_json_candidate or has_py_candidate):
        return raw_text, None, False
    if has_inline_stay_silent_call(raw_text):
        # Never strip stay_silent mid-stream so run_agent_event keeps first_audio_sec=None and rolls back.
        return raw_text, None, False

    unwrapped = _FENCED_JSON_TOOL_RE.sub(r"\1", raw_text).replace('<|"|>', '"')
    decoder = json.JSONDecoder()
    out_parts: list[str] = []
    notification: OccupantNotification | None = None
    end_requested = False
    cursor = 0
    idx = 0
    n = len(unwrapped)
    if has_json_candidate:
        while idx < n:
            brace_idx = unwrapped.find("{", idx)
            if brace_idx == -1:
                break
            try:
                parsed, end_idx = decoder.raw_decode(unwrapped, brace_idx)
            except json.JSONDecodeError:
                # Never strip or recover incomplete/malformed braces mid-stream.
                idx = brace_idx + 1
                continue
            if not isinstance(parsed, dict):
                idx = brace_idx + 1
                continue
            fn_field = parsed.get("function")
            if isinstance(fn_field, dict):
                fn_name = str(fn_field.get("name") or "").strip()
                nested_args = fn_field.get("arguments")
            else:
                fn_name = str(
                    parsed.get("name")
                    or parsed.get("tool")
                    or parsed.get("tool_name")
                    or fn_field
                    or ""
                ).strip()
                nested_args = parsed.get("arguments") or parsed.get("parameters")
            if fn_name == "stay_silent":
                return raw_text, None, False
            if fn_name not in {"notify_occupants", "end_session"}:
                idx = brace_idx + 1
                continue
            kwargs: dict[str, str] = {}
            for k, v in parsed.items():
                if k in {
                    "name",
                    "tool",
                    "tool_name",
                    "function",
                    "arguments",
                    "parameters",
                    "type",
                    "id",
                }:
                    continue
                if isinstance(v, bool):
                    kwargs[k.strip()] = "true" if v else "false"
                elif isinstance(v, str) and v.strip():
                    kwargs[k.strip()] = v.strip()
            if isinstance(nested_args, dict):
                for k, v in nested_args.items():
                    if isinstance(v, bool):
                        kwargs[str(k).strip()] = "true" if v else "false"
                    elif isinstance(v, str) and v.strip():
                        kwargs[str(k).strip()] = v.strip()
            elif isinstance(nested_args, str) and nested_args.strip():
                kwargs.update(_parse_inline_kwargs(nested_args))
            if fn_name == "notify_occupants":
                built = _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose)
                if built is not None:
                    notification = built
            elif fn_name == "end_session":
                end_requested = True
            out_parts.append(unwrapped[cursor:brace_idx])
            out_parts.append(" ")
            cursor = end_idx
            idx = end_idx

    stripped = unwrapped if cursor == 0 else "".join([*out_parts, unwrapped[cursor:]])

    # Also strip strictly complete, balanced Pythonic calls (e.g. notify_occupants(purpose="..."))
    stripped, py_notif, py_end, py_matched = _strip_balanced_pythonic_tool_calls(
        stripped,
        allowed_names=frozenset({"notify_occupants", "end_session"}),
        strict_complete=True,
        strip_backticks=True,
        fallback_purpose=fallback_purpose,
    )
    if py_notif is not None:
        notification = py_notif
    end_requested = end_requested or py_end

    if cursor == 0 and not py_matched:
        return raw_text, None, False
    if (
        "{" in stripped
        or "}" in stripped
        or "```" in stripped
        or any(m in stripped for m in _INLINE_TOOL_MARKERS)
    ):
        return raw_text, None, False
    return stripped.lstrip(), notification, end_requested


def extract_inline_tool_calls(
    raw_text: str,
    *,
    fallback_purpose: str = "",
) -> tuple[str, OccupantNotification | None, bool]:
    """Strip inline Gemma-4 curly-brace, raw JSON, or Pythonic tool calls so syntax is never spoken."""
    if not raw_text:
        return "", None, False
    notification: OccupantNotification | None = None
    end_requested = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal notification, end_requested
        fn_name = match.group(1)
        kwargs = _parse_inline_kwargs(match.group(2))
        if fn_name == "notify_occupants":
            built = _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose)
            if built is not None:
                notification = built
        elif fn_name == "end_session":
            end_requested = True
        return " "

    stripped, json_notif, json_end = _extract_raw_json_tool_objects(
        raw_text,
        fallback_purpose=fallback_purpose,
    )
    if json_notif is not None:
        notification = json_notif
    end_requested = end_requested or json_end
    stripped = _GEMMA4_TOOL_CALL_RE.sub(_replace, stripped)
    stripped, py_notif, py_end, _ = _strip_balanced_pythonic_tool_calls(
        stripped,
        allowed_names=frozenset({"notify_occupants", "end_session", "stay_silent"}),
        strict_complete=False,
        strip_backticks=True,
        fallback_purpose=fallback_purpose,
    )
    if py_notif is not None:
        notification = py_notif
    end_requested = end_requested or py_end
    if notification is not None or end_requested:
        stripped = stripped.replace("```", " ")
    stripped = _BARE_TOOL_NAME_RE.sub(" ", stripped)
    stripped = " ".join(_strip_control_tokens(stripped).split()).strip()
    return stripped, notification, end_requested


def has_inline_tool_marker(text: str) -> bool:
    """Return True if text contains braces or any inline tool-call marker."""
    return "{" in text or "}" in text or any(m in text for m in _INLINE_TOOL_MARKERS)


def detect_verbal_notification_claim(reply_text: str) -> bool:
    """Return True if assistant text explicitly claims first-person notification without a tool call."""
    if not reply_text:
        return False
    return bool(_VERBAL_NOTIFY_CLAIM_RE.search(reply_text))


def extract_ready_clause(
    buffer: str,
    *,
    is_first_clause: bool = False,
    min_split_chars: int = 85,
    first_clause_min_chars: int = 5,
    first_clause_comma_min_chars: int = 12,
    first_clause_soft_max_chars: int = 28,
    first_clause_hard_max_chars: int = 52,
) -> tuple[str | None, str]:
    """Pop a complete sentence/clause early for TTS overlap while blocking inline tool leaks."""
    if "{" in buffer or "}" in buffer or any(m in buffer for m in _INLINE_TOOL_MARKERS):
        return None, buffer
    if "[" in buffer:
        inc_match = _INCOMPLETE_TONE_TAG_RE.search(buffer)
        if inc_match is not None:
            if inc_match.start() == 0:
                return None, buffer
            prefix = buffer[: inc_match.start()]
            tail = buffer[inc_match.start() :]
            clause, prefix_rem = extract_ready_clause(
                prefix,
                is_first_clause=is_first_clause,
                min_split_chars=min_split_chars,
                first_clause_min_chars=first_clause_min_chars,
                first_clause_comma_min_chars=first_clause_comma_min_chars,
                first_clause_soft_max_chars=first_clause_soft_max_chars,
                first_clause_hard_max_chars=first_clause_hard_max_chars,
            )
            if clause is not None:
                return clause, f"{prefix_rem}{tail}"
            return None, buffer
    if is_first_clause:
        if len(buffer) < first_clause_min_chars:
            return None, buffer
        for first_match in _FIRST_CLAUSE_SPLIT_RE.finditer(buffer):
            end_idx = first_match.end()
            clause = buffer[:end_idx].strip()
            remainder = buffer[end_idx:]
            if clause and len(clause) >= first_clause_min_chars:
                return clause, remainder
        comma_min = max(first_clause_min_chars, first_clause_comma_min_chars)
        best_split: int | None = None
        for punct in (", ", "; ", " — ", "—"):
            search_from = max(0, comma_min - len(punct))
            idx = buffer.find(punct, search_from)
            if idx != -1:
                split_at = idx + len(punct)
                candidate = buffer[:split_at].strip()
                if len(candidate) >= comma_min and (best_split is None or split_at < best_split):
                    best_split = split_at
        if best_split is not None:
            return buffer[:best_split].strip(), buffer[best_split:].lstrip()
        if len(buffer) >= first_clause_soft_max_chars:
            for phrase_match in _PHRASE_BOUNDARY_RE.finditer(buffer):
                split_at = phrase_match.start()
                candidate = buffer[:split_at].strip()
                if len(candidate) >= comma_min:
                    return candidate, buffer[split_at:].lstrip()
        if len(buffer) >= first_clause_hard_max_chars and not buffer.rstrip().endswith(
            (".", "!", "?")
        ):
            space_idx = buffer.rfind(" ", comma_min, len(buffer) - 1)
            if space_idx != -1:
                candidate = buffer[:space_idx].strip()
                if len(candidate) >= comma_min:
                    return candidate, buffer[space_idx:].lstrip()
        return None, buffer

    if len(buffer) < min_split_chars:
        return None, buffer
    match = _CLAUSE_SPLIT_RE.search(buffer)
    if match:
        end_idx = match.end()
        clause = buffer[:end_idx].strip()
        remainder = buffer[end_idx:]
        if clause:
            return clause, remainder
    if len(buffer) >= min_split_chars + 40:
        for punct in (", ", "; ", " — "):
            idx = buffer.find(punct, min_split_chars // 2)
            if idx != -1:
                split_at = idx + len(punct)
                return buffer[:split_at].strip(), buffer[split_at:]
    return None, buffer


def parse_structured_tool_outcomes(
    tool_accum: dict[int, dict[str, str]],
    *,
    fallback_purpose: str = "",
) -> tuple[OccupantNotification | None, bool]:
    notification: OccupantNotification | None = None
    end_requested = False
    for item in tool_accum.values():
        name = item.get("name")
        raw_args = (item.get("arguments") or "").strip()
        kwargs: dict[str, str] = {}
        if raw_args:
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    kwargs = {
                        str(k): str(v).strip()
                        for k, v in parsed.items()
                        if v is not None and str(v).strip()
                    }
            except json.JSONDecodeError:
                kwargs = _parse_inline_kwargs(raw_args)
        if name == "notify_occupants":
            built = _build_notification_from_kwargs(kwargs, fallback_purpose=fallback_purpose)
            if built is not None:
                notification = built
        elif name == "end_session":
            end_requested = True
    return notification, end_requested


def has_stay_silent_tool_call(tool_accum: dict[int, dict[str, str]]) -> bool:
    """Return True if any structured tool call in tool_accum invoked stay_silent."""
    return any(item.get("name") == "stay_silent" for item in tool_accum.values())


def apply_phonetic_replacements(text: str, replacements: dict[str, str]) -> str:
    """Apply single-pass case-insensitive word-boundary phonetic replacements for non-IPA TTS engines."""
    if not text or not replacements:
        return text
    lookup: dict[str, str] = {}
    ordered_words: list[str] = []
    for word, rep in replacements.items():
        clean_word = str(word).strip()
        clean_rep = str(rep).strip()
        if not clean_word or not clean_rep:
            continue
        key = clean_word.lower()
        if key not in lookup:
            lookup[key] = clean_rep
            ordered_words.append(clean_word)
    if not ordered_words:
        return text
    ordered_words.sort(key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(w) for w in ordered_words) + r")\b",
        flags=re.IGNORECASE,
    )
    return pattern.sub(lambda m: lookup[m.group(0).lower()], text)


def resolve_tts_tone_routing(
    tone_or_cue: str | None,
    *,
    supports_instructions: bool,
    tone_voices: dict[str, str],
    tone_atempo: dict[str, float],
    base_voice: str | None = None,
    base_atempo: float | None = None,
) -> tuple[str | None, float | None]:
    """Map a tone name or inline cue to voice/atempo when instructions are unsupported."""
    if supports_instructions or not tone_or_cue:
        return base_voice, base_atempo
    cue = tone_or_cue.strip().lower()
    if not cue:
        return base_voice, base_atempo

    norm_voices = {str(k).strip().lower(): v for k, v in tone_voices.items() if str(k).strip()}
    norm_atempo = {str(k).strip().lower(): v for k, v in tone_atempo.items() if str(k).strip()}

    voice = base_voice
    if norm_voices:
        matched_voice = norm_voices.get(cue)
        if not matched_voice:
            for key in sorted(norm_voices, key=len, reverse=True):
                if re.search(rf"\b{re.escape(key)}\b", cue):
                    matched_voice = norm_voices[key]
                    break
        if matched_voice:
            voice = matched_voice

    atempo = base_atempo
    if norm_atempo:
        matched_atempo = norm_atempo.get(cue)
        if matched_atempo is None:
            for key in sorted(norm_atempo, key=len, reverse=True):
                if re.search(rf"\b{re.escape(key)}\b", cue):
                    matched_atempo = norm_atempo[key]
                    break
        if matched_atempo is not None:
            atempo = matched_atempo

    return voice, atempo


def has_inline_stay_silent_call(raw_text: str) -> bool:
    """Return True if raw_text contains an inline or bare stay_silent tool invocation."""
    if not raw_text or "stay_silent" not in raw_text:
        return False
    return bool(re.search(r"\bstay_silent\b", raw_text))


_OMNI_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_OMNI_UNCLOSED_THINK_RE = re.compile(r"<think\b.*$", re.DOTALL | re.IGNORECASE)
_OMNI_ROLE_PREFIX_RE = re.compile(
    r"^(?:<\|im_start\|>\s*(?:assistant|user)\s*\n?|(?:assistant|user)\s*:\s*)+",
    re.IGNORECASE,
)
_SPANISH_HINT_RE = re.compile(
    r"[¿¡]|\b(?:hola|buenos?\s+(?:d[ií]as|tardes|noches)|traigo|tengo|paquete|entrega|firma|gracias|por\s+favor|disculp[ae]|emergencia|agua|tuber[ií]a|fuga|oferta|estimado|dejarlo|puerta)\b",
    re.IGNORECASE,
)
_URGENT_HINT_RE = re.compile(
    r"\b(?:emergency|emergencia|urgent|urgente|water|agua|pipe|tuber[ií]a|burst|leak|fuga|flood|fire|incendio|smoke|humo|gas|alarm|alarma|911|injured|bleeding|help|ayuda)\b",
    re.IGNORECASE,
)
_OMNI_GUARDRAILS_MARKER = "QWEN3-OMNI GUARDRAILS:"


def is_qwen3_omni_model(model_id: str | None) -> bool:
    """Return True when ``model_id`` identifies a Qwen3-Omni model/alias."""
    return bool(model_id and "qwen3-omni" in model_id.strip().lower())


def strip_omni_role_prefix(text: str) -> str:
    """Strip leaked Qwen3-Omni `<think>` tags or role prefixes (`Assistant:`, `User:`)."""
    if not text:
        return ""
    cleaned = _OMNI_THINK_BLOCK_RE.sub("", text)
    cleaned = _OMNI_UNCLOSED_THINK_RE.sub("", cleaned).lstrip()
    return _OMNI_ROLE_PREFIX_RE.sub("", cleaned).strip()


def build_omni_empty_reply_fallback(
    *,
    visitor_transcript: str,
    notification: OccupantNotification | None,
    end_requested: bool,
) -> str:
    """Return a concise EN/ES spoken fallback when Qwen3-Omni Turn-2 emits empty text."""
    is_spanish = bool(_SPANISH_HINT_RE.search(visitor_transcript))
    combined = f"{visitor_transcript} {notification.purpose if notification else ''}"
    is_urgent = bool(_URGENT_HINT_RE.search(combined))

    if notification is not None:
        if end_requested:
            if is_spanish:
                return "Muchas gracias. Puede dejarlo junto a la puerta. ¡Que tenga un buen día!"
            return "Thank you! Please feel free to leave it by the door, and have a great day."
        if is_urgent:
            if is_spanish:
                return "Gracias por avisar. Ya alerté a la casa de inmediato sobre esto."
            return "Thank you for letting us know—I've alerted the household right away."
        if is_spanish:
            return "Gracias, ya avisé a la casa. Un momento, por favor."
        return "Got it, thank you—I've let the household know you're here."
    if end_requested:
        if is_spanish:
            return "No gracias, no estamos interesados hoy. Que tenga un buen día."
        return "No thank you, we're not interested today. Have a great day."
    return ""


def adapt_omni_system_prompt(base_prompt: str) -> str:
    """Adapt the shared concierge prompt for Qwen3-Omni's tool-call-first behavior.

    Idempotent: returns ``base_prompt`` unchanged if already adapted.
    """
    if _OMNI_GUARDRAILS_MARKER in base_prompt:
        return base_prompt
    adapted = base_prompt.replace(
        "- **Spoken-first ordering:** Output your brief spoken acknowledgment as the **very first tokens** before invoking `notify_occupants` or `end_session` (never emit a tool call first).",
        "- **Tool-call ordering:** Whenever a visitor states why they are here (delivery, visit, service, or solicitation), **invoke the required tool(s) (`notify_occupants` and/or `end_session`) in the same turn**. Never only promise in text to notify the household without actually calling `notify_occupants`, and never say goodbye without actually calling `end_session`.",
    )
    adapted = adapted.replace(
        "Thank them warmly **in their language**, invite them to leave it by the door, wish them a good day (don't tell them to wait), and call **both** `notify_occupants` and `end_session` in that same turn.",
        "Call **both** `notify_occupants` and `end_session` **and** thank them warmly **in their language**, invite them to leave it by the door, and wish them a good day (don't tell them to wait).",
    )
    adapted = adapted.replace(
        'speak a brief phrase first (3\u20136 words, e.g. "Got it, thank you."), call `notify_occupants` in the same turn, then add at most one short friendly sentence.',
        "call `notify_occupants` in this turn and reply with a brief warm acknowledgment (one short sentence).",
    )
    adapted = adapted.replace(
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, decline politely in one sentence first without `notify_occupants`, then call `end_session`.",
        "For unsolicited solicitors, canvassers, petitions, or fundraisers, call `end_session` (without `notify_occupants`) and decline politely in one sentence.",
    )
    omni_guardrails = (
        f"\n\n{_OMNI_GUARDRAILS_MARKER}\n"
        '- NEVER call `notify_occupants` or `end_session` on a greeting-only turn, a name-only turn (e.g., "My name is Alex"), unclear fragments, or ambient non-speech (dog bark, traffic, wind, background noise). Ask warmly how you can help instead.\n'
        "- NEVER call `end_session` when a delivery requires a signature, hand-off, or waiting (call ONLY `notify_occupants` and keep the conversation open).\n"
        "- If the visitor asks the time or weather, answer concisely using `<trusted_environment_context>` in plain spoken words and steer back to asking their name and how you can help—do NOT call any tools and never return an empty reply.\n"
        '- Speak directly to the visitor with NO role prefixes (never start with "Assistant:" or "user").'
    )
    return f"{adapted.rstrip()}{omni_guardrails}"


def build_omni_followup_extras(
    *,
    already_notified: bool,
    fn_name: str = "notify_occupants",
    end_requested: bool = False,
) -> dict[str, str]:
    """Return Strategy B tool-result guidance for Qwen3-Omni Turn-2 spoken replies."""
    if fn_name == "end_session":
        return {
            "next_action": (
                "Speak one short, polite closing sentence to the visitor now "
                "(if they are an unsolicited solicitor, decline politely). "
                "Do NOT call any further tools."
            )
        }
    if end_requested:
        return {
            "next_action": (
                "Thank the visitor warmly in their language, invite them to leave "
                "the item by the door, and wish them a good day in one short sentence. "
                "Do NOT tell them to wait. Do NOT call any further tools."
            )
        }
    if already_notified:
        return {
            "next_action": (
                "Speak one short natural sentence to the visitor now. "
                "Do NOT call any further tools."
            )
        }
    return {}
