from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from .dsp import LeadingSilenceTrimmer, Pcm24kTempoFilter
from .loom_engine import (
    TTS_STREAM_CHUNK_BYTES,
    LoomConversationEngine,
    LoomSessionContext,
    LoomTurnResult,
    _encode_pcm_multipart,
)
from .loom_text import (
    OccupantNotification,
    apply_phonetic_replacements,
    clean_stt_transcript,
    extract_completed_inline_tool_prefix,
    extract_inline_tone_cue,
    normalize_and_pad_stt_pcm16_16k,
    sanitize_tts_instructions,
    sanitize_tts_text,
)
from .metrics import AgentMetrics
from .prompts import CONCIERGE_TOOLS, load_prompt_catalog
from .rocm_lock import RocmLockfile
from .settings import Settings

LOGGER = logging.getLogger(__name__)

RocmSessionContext = LoomSessionContext
RocmTurnResult = LoomTurnResult


def _normalize_messages_for_llamacpp(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI chat messages for llama-server's Jinja chat template."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        cloned = dict(msg)
        if cloned.get("role") == "assistant" and cloned.get("content") is None:
            cloned["content"] = ""
        out.append(cloned)
    return out


class RocmConversationEngine(LoomConversationEngine):
    """First-class PyTorch ROCm + llama.cpp ROCm inference engine with slot KV reuse & HIP-graphed streaming TTS."""

    def __init__(
        self,
        *,
        settings: Settings,
        lock: RocmLockfile,
        metrics: AgentMetrics | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.rocm_lock = lock
        self.metrics = metrics
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None
        self.stt_model_id = lock.slots["stt"].model_id
        self.llm_model_id = lock.slots["llm_vision"].model_id
        self.tts_model_id = lock.slots["tts"].model_id

    @property
    def _llm_base_url(self) -> str:
        return self.settings.rocm_llm_url.rstrip("/")

    @property
    def _tts_model_name(self) -> str:
        return self.tts_model_id

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                transport=self._http_transport,
                timeout=httpx.Timeout(self.settings.rocm_request_timeout_seconds),
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=10,
                    keepalive_expiry=4.5,
                ),
            )
        return self._client

    async def prefill_session_context(
        self,
        *,
        ctx: LoomSessionContext,
        snapshot_jpeg: bytes | None = None,
    ) -> None:
        """Warm llama-server's pinned KV slot with system prompt + tools + porch camera snapshot."""
        catalog = load_prompt_catalog(settings=self.settings)
        if not ctx.messages:
            ctx.messages.append({"role": "system", "content": self._build_system_prompt(ctx)})

        env_note = ctx.environment_context.strip()
        env_prefix = (
            f"<trusted_environment_context>{env_note}</trusted_environment_context>\n"
            if env_note
            else ""
        )
        if snapshot_jpeg:
            b64_img = base64.b64encode(snapshot_jpeg).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": f"{env_prefix}{catalog.vision_prefill_with_image}"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
            ]
        else:
            user_content = f"{env_prefix}{catalog.vision_prefill_no_image}"

        prefill_user_msg = {"role": "user", "content": user_content}
        prefill_messages = _normalize_messages_for_llamacpp([*ctx.messages, prefill_user_msg])
        client = self._get_client()

        resp = await client.post(
            f"{self.settings.rocm_llm_url.rstrip('/')}/v1/chat/completions",
            json={
                "model": self._effective_llm_model(ctx),
                "messages": prefill_messages,
                "tools": CONCIERGE_TOOLS,
                "temperature": 0.1,
                "max_tokens": 36,
                "max_completion_tokens": 36,
                "stream": False,
                "id_slot": self.settings.rocm_llm_slot_id,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        msg_obj = (data.get("choices") or [{}])[0].get("message") or {}
        note = str(msg_obj.get("content") or "").strip()
        if snapshot_jpeg and note:
            ctx.visual_summary = note[:240]
        if note and not msg_obj.get("tool_calls"):
            ctx.messages.append(prefill_user_msg)
            ctx.messages.append({"role": "assistant", "content": note})

    async def refresh_visual_summary(
        self,
        *,
        ctx: LoomSessionContext,
        snapshot_jpeg: bytes,
    ) -> str:
        """Describe a refreshed standby frame without disturbing the active conversation message prefix."""
        if not snapshot_jpeg:
            return ""
        catalog = load_prompt_catalog(settings=self.settings)
        b64_img = base64.b64encode(snapshot_jpeg).decode("ascii")
        client = self._get_client()
        req_payload: dict[str, Any] = {
            "model": self._effective_llm_model(ctx),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": catalog.vision_prefill_with_image},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 60,
            "max_completion_tokens": 60,
            "stream": False,
            "id_slot": self.settings.rocm_llm_aux_slot_id,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        resp = await client.post(
            f"{self.settings.rocm_llm_url.rstrip('/')}/v1/chat/completions",
            json=req_payload,
        )
        if resp.status_code == 400 and self.settings.rocm_llm_aux_slot_id > 0:
            fallback_payload = dict(req_payload)
            fallback_payload["id_slot"] = -1
            resp = await client.post(
                f"{self.settings.rocm_llm_url.rstrip('/')}/v1/chat/completions",
                json=fallback_payload,
            )
        resp.raise_for_status()
        data = resp.json()
        msg_obj = (data.get("choices") or [{}])[0].get("message") or {}
        note = str(msg_obj.get("content") or "").strip()[:240]
        if note:
            ctx.visual_summary = note
            ctx.pending_camera_note = note
        ctx.standby_snapshot_refreshed = True
        return note

    async def transcribe_pcm16_16k(self, pcm16_16k: bytes) -> tuple[str, float]:
        if not pcm16_16k:
            return "", 0.0
        prepared_pcm = normalize_and_pad_stt_pcm16_16k(pcm16_16k)
        body, content_type = _encode_pcm_multipart(self.stt_model_id, prepared_pcm)
        t0 = time.perf_counter()
        client = self._get_client()
        resp = await client.post(
            f"{self.settings.rocm_speech_url.rstrip('/')}/v1/audio/transcriptions",
            content=body,
            headers={"Content-Type": content_type},
        )
        resp.raise_for_status()
        payload = resp.json()
        elapsed = time.perf_counter() - t0
        if self.metrics is not None:
            self.metrics.observe_stt_latency(elapsed)
        return clean_stt_transcript(str(payload.get("text") or "")), elapsed

    async def stream_tts_clause(
        self,
        text: str,
        *,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        on_tts_pcm24k: Callable[[bytes, int], Any],
        on_tts_clause_start: Callable[[str, int], None] | None = None,
        instructions_override: str | None = None,
        voice_override: str | None = None,
        atempo_override: float | None = None,
        supports_instructions_override: bool | None = None,
        tts_model_override: str | None = None,
    ) -> bool:
        cleaned = sanitize_tts_text(text)
        if not cleaned or is_cancelled():
            return False
        if on_tts_clause_start is not None:
            on_tts_clause_start(cleaned, generation_id)
        target_model = (tts_model_override or "").strip() or self.tts_model_id
        tts_input = cleaned
        if "kokoro" not in target_model.lower() and self.settings.loom_tts_phonetic_replacements:
            tts_input = apply_phonetic_replacements(
                tts_input,
                self.settings.loom_tts_phonetic_replacements,
            )
        voice = (voice_override or "").strip() or self.settings.loom_tts_voice
        payload: dict[str, Any] = {
            "model": target_model,
            "input": tts_input,
            "voice": voice,
            "response_format": "pcm",
        }
        supports_instructions = (
            self.settings.loom_tts_supports_instructions
            if supports_instructions_override is None
            else supports_instructions_override
        )
        if supports_instructions:
            override_clean = sanitize_tts_instructions(instructions_override or "")
            instructions = override_clean or sanitize_tts_instructions(
                self.settings.loom_tts_instructions
            )
            if instructions:
                payload["instructions"] = instructions

        effective_atempo = (
            self.settings.loom_tts_atempo if atempo_override is None else atempo_override
        )
        use_atempo = abs(effective_atempo - 1.0) > 1e-3 and "kokoro" not in target_model.lower()
        tempo_filter = Pcm24kTempoFilter(effective_atempo) if use_atempo else None
        silence_trimmer = LeadingSilenceTrimmer()

        client = self._get_client()
        carry = bytearray()
        async with client.stream(
            "POST",
            f"{self.settings.rocm_speech_url.rstrip('/')}/v1/audio/speech",
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(TTS_STREAM_CHUNK_BYTES):
                if is_cancelled():
                    return False
                if not chunk:
                    continue
                if tempo_filter is not None:
                    filtered = tempo_filter.push(chunk)
                    if filtered:
                        carry.extend(filtered)
                else:
                    carry.extend(chunk)
                even_len = len(carry) - (len(carry) % 2)
                if even_len > 0:
                    trimmed = silence_trimmer.push(bytes(carry[:even_len]))
                    del carry[:even_len]
                    if trimmed:
                        on_tts_pcm24k(trimmed, generation_id)
        if tempo_filter is not None and not is_cancelled():
            flushed = tempo_filter.flush()
            if flushed:
                carry.extend(flushed)
            even_len = len(carry) - (len(carry) % 2)
            if even_len > 0 and not is_cancelled():
                trimmed = silence_trimmer.push(bytes(carry[:even_len]))
                del carry[:even_len]
                if trimmed:
                    on_tts_pcm24k(trimmed, generation_id)
        if not is_cancelled():
            tail = silence_trimmer.flush()
            even_tail = len(tail) - (len(tail) % 2)
            if even_tail > 0 and not is_cancelled():
                on_tts_pcm24k(tail[:even_tail], generation_id)
        return not is_cancelled()

    async def _run_single_llm_stream(
        self,
        *,
        ctx: LoomSessionContext,
        llm_t0: float,
        ttft_sec: float | None,
        kv_attached_tokens: int | None,
        generation_id: int,
        is_cancelled: Callable[[], bool],
        deliver_pcm: Callable[[bytes, int], None],
        on_tts_clause_start: Callable[[str, int], None] | None,
        tone_state: dict[str, str] | None = None,
        fallback_purpose: str = "",
        on_inline_tool: Callable[[OccupantNotification | None, bool], None] | None = None,
    ) -> tuple[str, str, dict[int, dict[str, str]], float | None, int | None, bool]:
        from .loom_text import extract_ready_clause

        full_parts: list[str] = []
        clause_buf = ""
        emitted_any_clause = False
        tool_accum: dict[int, dict[str, str]] = {}
        active_tone = tone_state if tone_state is not None else {"cue": ""}
        client = self._get_client()
        adapted_messages = _normalize_messages_for_llamacpp(ctx.messages)

        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _tts_consumer() -> bool:
            while True:
                item = await tts_queue.get()
                if item is None:
                    return True
                voice_override, atempo_override = self._resolve_inline_tone_voice_and_atempo(
                    ctx, active_tone["cue"]
                )
                ok = await self.stream_tts_clause(
                    item,
                    generation_id=generation_id,
                    is_cancelled=is_cancelled,
                    on_tts_pcm24k=deliver_pcm,
                    on_tts_clause_start=on_tts_clause_start,
                    instructions_override=(active_tone["cue"] or ctx.tts_instructions or None),
                    voice_override=voice_override,
                    atempo_override=atempo_override,
                    supports_instructions_override=ctx.tts_supports_instructions,
                    tts_model_override=(ctx.tts_model or None),
                )
                if not ok and is_cancelled():
                    return False

        tts_task: asyncio.Task[bool] = asyncio.create_task(_tts_consumer())
        aborted = False
        stream_completed = False
        try:
            async with client.stream(
                "POST",
                f"{self.settings.rocm_llm_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": self._effective_llm_model(ctx),
                    "messages": adapted_messages,
                    "tools": CONCIERGE_TOOLS,
                    "temperature": 0.3,
                    "max_tokens": 140,
                    "max_completion_tokens": 140,
                    "stream": True,
                    "id_slot": self.settings.rocm_llm_slot_id,
                    "cache_prompt": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            ) as resp:
                resp.raise_for_status()
                async for raw_line in resp.aiter_lines():
                    if is_cancelled():
                        aborted = True
                        break
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        timings_obj = event.get("timings")
                        if isinstance(timings_obj, dict) and isinstance(
                            timings_obj.get("cache_n"), int
                        ):
                            kv_attached_tokens = int(timings_obj["cache_n"])
                        usage_obj = event.get("usage")
                        if isinstance(usage_obj, dict):
                            ptd = usage_obj.get("prompt_tokens_details")
                            if isinstance(ptd, dict) and isinstance(ptd.get("cached_tokens"), int):
                                kv_attached_tokens = int(ptd["cached_tokens"])

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if ttft_sec is None and (delta.get("content") or delta.get("tool_calls")):
                        ttft_sec = time.perf_counter() - llm_t0
                        if self.metrics is not None:
                            self.metrics.observe_llm_ttft(ttft_sec)

                    content_piece = delta.get("content")
                    if isinstance(content_piece, str) and content_piece:
                        full_parts.append(content_piece)
                        clause_buf += content_piece
                        if ("{" in clause_buf and "}" in clause_buf) or (
                            "(" in clause_buf
                            and ")" in clause_buf
                            and ("notify_occupants" in clause_buf or "end_session" in clause_buf)
                        ):
                            stripped_tool_buf, early_notif, early_end = (
                                extract_completed_inline_tool_prefix(
                                    clause_buf,
                                    fallback_purpose=fallback_purpose,
                                )
                            )
                            if (
                                early_notif is not None or early_end
                            ) and on_inline_tool is not None:
                                on_inline_tool(early_notif, early_end)
                            if stripped_tool_buf != clause_buf:
                                clause_buf = stripped_tool_buf
                        if "[" in clause_buf and "]" in clause_buf:
                            raw_had_trailing_ws = clause_buf[-1:].isspace()
                            stripped_buf, found_cue = extract_inline_tone_cue(clause_buf)
                            if found_cue and not active_tone["cue"]:
                                active_tone["cue"] = found_cue
                            if stripped_buf != clause_buf:
                                clause_buf = (
                                    f"{stripped_buf} "
                                    if (stripped_buf and raw_had_trailing_ws)
                                    else stripped_buf
                                )
                        while True:
                            clause, clause_buf = extract_ready_clause(
                                clause_buf,
                                is_first_clause=not emitted_any_clause,
                            )
                            if clause is None:
                                break
                            sanitized_clause = (
                                self._sanitize_model_reply(clause, ctx=ctx)
                                if not emitted_any_clause
                                else clause
                            )
                            if not sanitized_clause:
                                continue
                            emitted_any_clause = True
                            tts_queue.put_nowait(sanitized_clause)

                    for tc in delta.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        fn = tc.get("function") or {}
                        slot = tool_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
            stream_completed = True
        finally:
            if aborted or not stream_completed or is_cancelled():
                tts_task.cancel()
                try:
                    await tts_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    if stream_completed:
                        raise
                    LOGGER.debug("Ignoring secondary ROCm TTS error during LLM unwind: %s", exc)
            else:
                tts_queue.put_nowait(None)
                tts_ok = await tts_task
                if not tts_ok and is_cancelled():
                    aborted = True

        return (
            "".join(full_parts).strip(),
            clause_buf,
            tool_accum,
            ttft_sec,
            kv_attached_tokens,
            aborted,
        )
