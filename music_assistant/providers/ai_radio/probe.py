"""
A rehearsal of one segment: written, spoken and dressed like a break, played on a speaker.

Lets a host be tuned in the editor, from the prompt to the voice and the jingles, without
starting a show. Nothing of it is remembered: the host's break memory stays as it was.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import wave
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import MediaType, StreamType
from music_assistant_models.errors import AudioError, InvalidDataError, MusicAssistantError

from music_assistant.helpers.ffmpeg import get_ffmpeg_stream

from .constants import (
    CLIP_COPY_FORMAT,
    NO_WEATHER_DATA_INSTRUCTION,
    PROBE_CLIP_PREFIX,
    PROBE_EXAMPLE_SONGS,
    PROBE_RENDER_TIMEOUT,
    PROBE_SONG_LOOKAHEAD,
    RECENT_NEWS_PLACEHOLDER,
    TTS_CLIP_PCM_FORMAT,
    WEATHER_PLACEHOLDER_TOKENS,
)
from .effects import (
    jingle_candidates,
    jingle_occasion,
    normalize_effects,
    pick_jingle,
    strip_jingle_words,
)
from .helpers import check_player_access, coerce_int, soft_limit_text
from .rendering import ClipAudio, clip_filters

if TYPE_CHECKING:
    import datetime

    from music_assistant_models.media_items import AudioFormat

    from music_assistant.mass import MusicAssistant
    from music_assistant.models.plugin import TTSEngine

    from .effects import ClipEffects


class AIRadioProbeMixin:
    """Rehearses a segment of a host that may not even be saved yet."""

    if TYPE_CHECKING:
        mass: MusicAssistant

        def _configured_now(self) -> datetime.datetime: ...

        def _apply_break_memory(self, prompt: str, host_id: str, news: bool) -> str: ...

        async def _generate_text(
            self, instructions: str, prompt: str, web_mode: str, language: str | None = None
        ) -> str: ...

        async def _resolve_deferred_placeholders(
            self, prompt: str, seconds_until_airtime: float
        ) -> dict[str, str]: ...

        def _tts_language(self, host_language: str | None = None) -> str | None: ...

        async def _get_tts_engine(self, engine_uid: str | None = None) -> TTSEngine: ...

        async def _render_tts_media(
            self,
            text: str,
            engine: TTSEngine,
            language: str | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[str, StreamType, AudioFormat, bool]: ...

        async def _keep_local_copy(self, url: str, verify_ssl: bool = True) -> str: ...

        async def _probe_duration(self, path: str, verify_ssl: bool = True) -> int | None: ...

        async def _measure_loudness(self, path: str, verify_ssl: bool = True) -> float | None: ...

        def _loudness_gain(self, queue_id: str, loudness: float | None) -> float | None: ...

        async def _measured_effects(
            self,
            effects: dict[str, Any],
            jingle: str,
            jingle_after: str,
            queue_id: str,
            voice_loudness: float | None,
        ) -> ClipEffects | None: ...

        def _jingle_preview_url(self, path: Path) -> str: ...

    async def probe_segment(
        self, host: dict[str, Any], section: dict[str, Any], player_id: str
    ) -> dict[str, Any]:
        """
        Rehearse one segment of a host on a player, and return what was said.

        :param host: The host as the editor has it, saved or not.
        :param section: The segment: its prompt, web search, length and opening jingle.
        :param player_id: The player to play it on, whose queue lends it its songs.
        """
        check_player_access(player_id)
        prompt = str(section.get("prompt") or "").strip()
        if not prompt:
            raise InvalidDataError("The segment has no prompt to rehearse")
        effects = normalize_effects(host.get("effects"))
        web_mode = str(section.get("web_search") or "disabled")
        news = web_mode == "force" or RECENT_NEWS_PLACEHOLDER in prompt
        weather = any(token in prompt for token in WEATHER_PLACEHOLDER_TOKENS)
        resolved = await self._probe_prompt(prompt, player_id)
        text = await self._generate_text(
            instructions=str(host.get("instructions") or ""),
            prompt=self._apply_break_memory(resolved, str(host.get("id") or ""), news=news),
            web_mode=web_mode,
            language=str(host.get("language") or ""),
        )
        text = strip_jingle_words(text, effects.get("jingles") or [])
        max_chars = coerce_int((section.get("constraints") or {}).get("max_chars"), 0)
        if max_chars > 0:
            text = soft_limit_text(text, max_chars=max_chars)
        if not text.strip():
            raise MusicAssistantError("The AI wrote nothing for this segment")
        jingle = self._probe_jingle(effects, section, news, weather)
        pcm = await self._probe_audio(host, effects, jingle, text, player_id)
        path = await asyncio.to_thread(_write_probe, pcm)
        await self.mass.players.play_announcement(
            player_id, self._jingle_preview_url(path), pre_announce=False
        )
        return {
            "text": text,
            "jingle": jingle,
            "seconds": round(len(pcm) / TTS_CLIP_PCM_FORMAT.pcm_sample_size, 1),
        }

    async def _probe_prompt(self, prompt: str, player_id: str) -> str:
        """Return the prompt with the songs of the player's queue, or examples, filled in."""
        songs = self._probe_songs(player_id)
        deferred = await self._resolve_deferred_placeholders(prompt, 0)
        for token in WEATHER_PLACEHOLDER_TOKENS:
            if token in prompt and not deferred.get(token):
                # a rehearsal airs anyway, so the LLM is told to leave the weather out
                deferred[token] = NO_WEATHER_DATA_INSTRUCTION
        values = {
            "<prev_songinfo>": songs[0],
            "<next_songinfo>": songs[1],
            "<very_next_songinfo>": songs[2],
            **deferred,
        }
        for key, value in values.items():
            prompt = prompt.replace(key, value)
        return prompt

    def _probe_songs(self, player_id: str) -> list[str]:
        """Return the song playing on the player and the two after it, examples where unknown."""
        found: list[str] = []
        queue = self.mass.player_queues.get_active_queue(player_id)
        item = queue.current_item if queue is not None else None
        # the songs around a break are what the placeholders name, so a clip is passed over;
        # the look ahead is bounded, a repeating queue of clips would go round for ever
        for _ in range(PROBE_SONG_LOOKAHEAD):
            if queue is None or item is None or len(found) == len(PROBE_EXAMPLE_SONGS):
                break
            if item.media_type == MediaType.TRACK:
                found.append(item.name)
            item = self.mass.player_queues.get_next_item(queue.queue_id, item.queue_item_id)
        return [*found, *PROBE_EXAMPLE_SONGS[len(found) :]]

    def _probe_jingle(
        self, effects: dict[str, Any], section: dict[str, Any], news: bool, weather: bool
    ) -> str:
        """Return the source of the jingle the rehearsal opens with, empty for none."""
        if not effects.get("jingles") or section.get("jingle_before") == "never":
            return ""
        # a rehearsal plays the opener whenever one fits, so it can be heard
        candidates = jingle_candidates(
            effects, jingle_occasion(news, weather, ""), self._configured_now().hour, always=True
        )
        jingle = pick_jingle(candidates, set())
        return str(jingle["source"]) if jingle else ""

    async def _probe_audio(
        self, host: dict[str, Any], effects: dict[str, Any], jingle: str, text: str, player_id: str
    ) -> bytes:
        """Return the script spoken, levelled and dressed like a break, as PCM."""
        queue = self.mass.player_queues.get_active_queue(player_id)
        queue_id = queue.queue_id if queue else self.mass.player_queues.queue_id_for(player_id)
        engine = await self._get_tts_engine(str(host.get("tts_engine") or "") or None)
        path, stream_type, audio_format, verify_ssl = await self._render_tts_media(
            text,
            engine,
            self._tts_language(str(host.get("language") or "")),
            host.get("options") or {},
        )
        copy = ""
        if stream_type == StreamType.HTTP:
            copy = path = await self._keep_local_copy(path, verify_ssl)
            audio_format = CLIP_COPY_FORMAT
        try:
            duration = await self._probe_duration(path, verify_ssl)
            loudness = await self._measure_loudness(path, verify_ssl)
            clip = ClipAudio(
                path,
                audio_format,
                self._loudness_gain(queue_id, loudness),
                verify_ssl,
                effects=await self._measured_effects(effects, jingle, "", queue_id, loudness),
                voice_seconds=duration,
            )
            return await _clip_pcm(clip)
        finally:
            if copy:
                await asyncio.to_thread(Path(copy).unlink, missing_ok=True)


async def _clip_pcm(clip: ClipAudio) -> bytes:
    """Return a dressed clip as PCM."""
    chunks: list[bytes] = []
    try:
        async with (
            asyncio.timeout(PROBE_RENDER_TIMEOUT),
            aclosing(
                get_ffmpeg_stream(
                    audio_input=clip.path,
                    input_format=clip.input_format,
                    output_format=TTS_CLIP_PCM_FORMAT,
                    filter_params=clip_filters(clip),
                    verify_ssl=clip.verify_ssl,
                )
            ) as pcm_stream,
        ):
            async for chunk in pcm_stream:
                chunks.append(chunk)
    except (TimeoutError, AudioError) as err:
        raise MusicAssistantError(
            f"The rehearsal could not be rendered: {str(err) or type(err).__name__}"
        ) from err
    if not chunks:
        raise MusicAssistantError("The rehearsal came out silent")
    return b"".join(chunks)


def _write_probe(pcm: bytes) -> Path:
    """Write the rehearsal to a WAV file, replacing the ones before, and return its path."""
    # only the latest rehearsal is ever played, and one left from before a restart is no
    # longer anyone's
    for earlier in Path(tempfile.gettempdir()).glob(f"{PROBE_CLIP_PREFIX}*"):
        earlier.unlink(missing_ok=True)
    handle, name = tempfile.mkstemp(prefix=PROBE_CLIP_PREFIX, suffix=".wav")
    target = Path(name)
    try:
        with os.fdopen(handle, "wb") as probe_file, wave.open(probe_file, "wb") as wav:
            wav.setnchannels(TTS_CLIP_PCM_FORMAT.channels)
            wav.setsampwidth(TTS_CLIP_PCM_FORMAT.bit_depth // 8)
            wav.setframerate(TTS_CLIP_PCM_FORMAT.sample_rate)
            wav.writeframes(pcm)
    except OSError:
        target.unlink(missing_ok=True)
        raise
    return target
