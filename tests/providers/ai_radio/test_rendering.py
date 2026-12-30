"""Unit tests for AI Radio just-in-time clip rendering."""

from __future__ import annotations

import asyncio
import itertools
import logging
import os
import shutil
import tempfile
import time
from collections.abc import AsyncGenerator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest
from music_assistant_models.enums import (
    ContentType,
    MediaType,
    PlaybackState,
    StreamType,
    VolumeNormalizationMode,
)
from music_assistant_models.errors import (
    InvalidDataError,
    MediaNotFoundError,
    MusicAssistantError,
    QueueEmpty,
    ResourceBusyError,
)
from music_assistant_models.media_items import (
    AudioFormat,
    ProviderMapping,
    SoundEffect,
    Track,
)
from music_assistant_models.queue_item import QueueItem
from music_assistant_models.streamdetails import StreamDetails, TailOverlap

from music_assistant.constants import (
    CONF_VALUE_DISABLED,
    CONF_VALUE_ENABLED,
    CONF_VOLUME_NORMALIZATION,
    CONF_VOLUME_NORMALIZATION_TARGET,
    CONF_VOLUME_NORMALIZATION_TRACKS,
    PlaybackMethod,
)
from music_assistant.helpers.dsp import ComplexFilter
from music_assistant.helpers.tags import AudioTags
from music_assistant.helpers.tts import TTSLanguageNotSupportedError
from music_assistant.models.player_protocol import PlayerProtocol
from music_assistant.models.plugin import PluginProvider, TTSEngine
from music_assistant.providers.ai_radio.break_log import AIRadioBreakLogMixin
from music_assistant.providers.ai_radio.clip_effects import AIRadioClipEffectsMixin
from music_assistant.providers.ai_radio.constants import (
    ATTR_ALLOW_POST,
    ATTR_HOST_ID,
    ATTR_JINGLE,
    ATTR_JINGLE_AFTER,
    ATTR_JINGLE_AFTER_MODE,
    ATTR_JINGLE_BEFORE_MODE,
    ATTR_MAX_CHARS,
    ATTR_PROMPT,
    ATTR_QUEUE_DJ,
    ATTR_RENDERED_TEXT,
    ATTR_SESSION_ID,
    ATTR_SLOT_WHEN,
    ATTR_STATION_ID,
    ATTR_WEATHER_REQUIRED,
    ATTR_WEB_SEARCH_MODE,
    BREAK_MEMORY_BREAKS_INSTRUCTION,
    BREAK_MEMORY_EMPTY,
    BREAK_MEMORY_NEWS_INSTRUCTION,
    CLIP_COPY_LIFETIME,
    CLIP_COPY_PREFIX,
    CONF_BREAK_MEMORY,
    CONF_TTS_ENGINE,
    CONF_TTS_LOUDNESS_BOOST,
    DEFAULT_LLM_INSTRUCTIONS,
    FALLBACK_TRACK_SECONDS,
    MIN_CLIP_COPY_BYTES,
    MIN_LOUDNESS_REFERENCE_SECONDS,
    NO_WEATHER_DATA_INSTRUCTION,
    TTS_CLIP_PCM_FORMAT,
    TTS_PEAK_CEILING_DB,
    TTS_SPEECHNORM_FILTER,
)
from music_assistant.providers.ai_radio.effects import normalize_effects
from music_assistant.providers.ai_radio.lead_in import AIRadioLeadInMixin
from music_assistant.providers.ai_radio.memory import AIRadioMemoryMixin
from music_assistant.providers.ai_radio.models import DJQueueState, RenderHealth
from music_assistant.providers.ai_radio.rendering import AIRadioRenderMixin

from .events import ProviderEventRecorder
from .playback import playback_protocol, queue_controller, sync_group

AMSTERDAM = ZoneInfo("Europe/Amsterdam")


@pytest.fixture(autouse=True)
def resolved_ai_engine(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Resolve no AI engine, so a failed generation names the configured one."""
    resolve = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.resolve_ai_engine_setting", resolve
    )
    return resolve


class DummyRenderer(
    ProviderEventRecorder,
    AIRadioMemoryMixin,
    AIRadioRenderMixin,
    AIRadioLeadInMixin,
    AIRadioBreakLogMixin,
    AIRadioClipEffectsMixin,
):
    """Minimal harness exposing the render path."""

    domain = "ai_radio"
    instance_id = "ai_radio--test"

    def __init__(self) -> None:
        """Initialize the harness with recording stubs."""
        self.logger = logging.getLogger("tests.ai_radio.rendering")
        # tests that need the server give it the attributes they use
        self.mass: Any = SimpleNamespace()
        self._hosts: dict[str, dict[str, Any]] = {}
        self._dj_queues: dict[str, DJQueueState] = {}
        self.paused: list[tuple[str, str]] = []
        self.llm_calls = 0
        self.llm_prompts: list[str] = []
        self.tts_texts: list[str] = []
        self.tts_options: list[dict[str, Any] | None] = []
        self.weather_calls = 0
        self.fail_generation = False
        self.generation_error: Exception = RuntimeError("llm down")
        self.fail_tts = False
        self.unavailable_tts_engines: set[str] = set()
        self.measure_calls: list[str] = []
        self.measured_loudness: float | None = None
        self.break_memory_enabled = True
        self.memory_writes = 0
        self.copied_urls: list[str] = []
        self.llm_reply = "Good evening, it is warm out."
        # the genres of the song after the clip, None for no song
        self.next_genres: set[str] | None = None

    def get_setup_value(self, key: str, default: Any = None) -> Any:
        """Return the engine every setup value names."""
        return "engine-x"

    def _configured_now(self) -> Any:
        return __import__("datetime").datetime(2026, 7, 30, 18, 30)

    def _pause_queue_dj(self, queue_id: str, failed_item_id: str) -> None:
        """Record the queue whose DJ would pause instead of pausing it."""
        self.paused.append((queue_id, failed_item_id))

    async def _generate_text(
        self, instructions: str, prompt: str, web_mode: str, language: str | None = None
    ) -> str:
        # a real suspension point so concurrent callers actually interleave under
        # asyncio.gather, otherwise the lock in get_stream_details is never exercised
        await asyncio.sleep(0)
        self.llm_calls += 1
        if self.fail_generation:
            raise self.generation_error
        self.llm_prompts.append(prompt)
        return self.llm_reply

    async def _write_break_memory(self) -> None:
        self.memory_writes += 1

    async def _prepare_weather_tokens(self) -> dict[str, str]:
        self.weather_calls += 1
        return {"<weather_hourly>": f"fresh weather {self.weather_calls}"}

    async def _get_tts_engine(self, engine_uid: str | None = None) -> TTSEngine:
        """Return a stand-in for the first available engine: the host's, then the default."""
        for uid in (engine_uid, self.get_setup_value(CONF_TTS_ENGINE)):
            if uid and uid not in self.unavailable_tts_engines:
                engine = MagicMock(spec=TTSEngine)
                engine.uid = uid
                return engine
        raise MusicAssistantError("No text-to-speech engine available")

    async def _render_tts_media(
        self,
        text: str,
        engine: TTSEngine,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[str, StreamType, AudioFormat, bool]:
        self.tts_texts.append(text)
        self.tts_options.append(options)
        if self.fail_tts:
            raise RuntimeError("tts quota exceeded")
        return (
            f"http://ha.invalid/api/tts_proxy/{len(self.tts_texts)}.mp3",
            StreamType.HTTP,
            AudioFormat(content_type=ContentType.MP3),
            True,
        )

    async def _keep_local_copy(self, url: str, verify_ssl: bool = True) -> str:
        self.copied_urls.append(url)
        return f"/media/copies/ma_ai_radio_clip_{len(self.copied_urls)}.wav"

    async def _probe_duration(self, path: str, verify_ssl: bool = True) -> int | None:
        return 9

    async def _measure_loudness(
        self,
        path: str,
        verify_ssl: bool = True,
        prefilter: str = TTS_SPEECHNORM_FILTER,
        max_seconds: int | None = None,
    ) -> float | None:
        if not prefilter:
            # a jingle or a bed
            return -20.0
        self.measure_calls.append(path)
        return self.measured_loudness


class RealTtsRenderer(DummyRenderer):
    """Harness that exercises the mixin's real TTS path instead of the DummyRenderer stub."""

    _render_tts_media = AIRadioRenderMixin._render_tts_media


def _tts_renderer(path: str, audio_format: AudioFormat | None = None) -> RealTtsRenderer:
    """Build a renderer whose TTS engine returns StreamDetails carrying the given path."""
    renderer = RealTtsRenderer()
    plugin = MagicMock(spec=PluginProvider)
    plugin.instance_id = "hass_1"
    plugin.get_tts_message = AsyncMock(
        return_value=SimpleNamespace(
            path=path,
            audio_format=audio_format or AudioFormat(content_type=ContentType.UNKNOWN),
            verify_ssl=False,
        )
    )
    engine = TTSEngine(id="tts.cloud", name="Cloud", provider=plugin)
    cast("Any", renderer)._get_tts_engine = AsyncMock(return_value=engine)
    return renderer


def _clip_item(clip_id: str, queue_id: str = "player_a", **overrides: Any) -> QueueItem:
    """Build a queue item for a pending AI Radio clip."""
    attributes: dict[str, Any] = {
        ATTR_SESSION_ID: "sess",
        ATTR_STATION_ID: "st",
        ATTR_PROMPT: "It is <timestamp>. Weather: <weather_hourly>.",
        ATTR_MAX_CHARS: 300,
        ATTR_WEB_SEARCH_MODE: "disabled",
    }
    attributes.update(overrides)
    media_item = SoundEffect(
        item_id=clip_id,
        provider="ai_radio--test",
        name="Weather",
        provider_mappings={
            ProviderMapping(
                item_id=clip_id,
                provider_domain="ai_radio",
                provider_instance="ai_radio--test",
            )
        },
    )
    return QueueItem(
        queue_id=queue_id,
        queue_item_id=f"qi_{clip_id}",
        name="Weather",
        duration=None,
        media_item=media_item,
        extra_attributes=attributes,
    )


def _attach_queues(renderer: DummyRenderer, queues: dict[str, list[QueueItem]]) -> list[bool]:
    """Wire a minimal player_queues stub and return the signal_update call log."""
    signals: list[bool] = []
    cast("Any", renderer).mass = SimpleNamespace(
        player_queues=SimpleNamespace(
            all=lambda: tuple(SimpleNamespace(queue_id=queue_id) for queue_id in queues),
            get=lambda _queue_id: None,
            items=lambda queue_id, limit=500, offset=0: queues.get(queue_id, [])[
                offset : offset + limit
            ],
            index_by_id=lambda queue_id, queue_item_id: next(
                (
                    index
                    for index, item in enumerate(queues.get(queue_id, []))
                    if item.queue_item_id == queue_item_id
                ),
                None,
            ),
            signal_update=lambda _queue_id, items_changed=False: signals.append(items_changed),
            get_next_item=lambda _queue_id, _item_id: (
                None
                if renderer.next_genres is None
                else SimpleNamespace(
                    media_item=SimpleNamespace(
                        metadata=SimpleNamespace(genres=renderer.next_genres)
                    )
                )
            ),
        ),
        metadata=SimpleNamespace(locale="en_US"),
    )
    _attach_normalization(renderer, queue_ids=tuple(queues))
    return signals


def _attach_queue(renderer: DummyRenderer, items: list[QueueItem]) -> list[bool]:
    """Wire a single-queue player_queues stub and return the signal_update call log."""
    return _attach_queues(renderer, {"player_a": items})


def _attach_normalization(
    renderer: DummyRenderer,
    *,
    enabled: bool = True,
    target: int = -14,
    boost: int = 3,
    tracks_mode: str = VolumeNormalizationMode.FALLBACK_DYNAMIC.value,
    queue_ids: tuple[str, ...] = ("player_a",),
) -> None:
    """Wire the queue, streams and provider config that decide the clip's loudness gain."""

    def queue_setting(queue_id: str, key: str, default: str) -> str:
        assert queue_id in queue_ids
        assert key == CONF_VOLUME_NORMALIZATION
        assert default == CONF_VALUE_ENABLED
        return CONF_VALUE_ENABLED if enabled else CONF_VALUE_DISABLED

    def streams_setting(key: str, **_kwargs: Any) -> str | int:
        if key == CONF_VOLUME_NORMALIZATION_TRACKS:
            return tracks_mode
        assert key == CONF_VOLUME_NORMALIZATION_TARGET
        return target

    def provider_setting(key: str) -> int | bool:
        if key == CONF_BREAK_MEMORY:
            return bool(cast("Any", renderer).break_memory_enabled)
        assert key == CONF_TTS_LOUDNESS_BOOST
        return boost

    mass = cast("Any", renderer).mass
    mass.config = SimpleNamespace(get_effective_player_queue_config_value=queue_setting)
    mass.streams = SimpleNamespace(get_config_value=streams_setting)
    cast("Any", renderer).config = SimpleNamespace(get_value=provider_setting)


async def test_render_resolves_deferred_placeholders_at_render_time() -> None:
    """The prompt sent to the LLM carries render-time weather, not plan-time."""
    renderer = DummyRenderer()
    item = _clip_item("sess_001")
    _attach_queue(renderer, [item])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.weather_calls == 1
    assert "fresh weather 1" in renderer.llm_prompts[0]
    assert "<timestamp>" not in renderer.llm_prompts[0]
    assert streamdetails.media_type == MediaType.SOUND_EFFECT
    assert streamdetails.stream_type == StreamType.LOCAL_FILE
    assert streamdetails.duration == 9
    assert streamdetails.expiration == CLIP_COPY_LIFETIME
    assert streamdetails.can_seek is False
    assert streamdetails.allow_seek is False


async def test_render_caches_the_script_and_the_minted_media() -> None:
    """A second render within the cache window reuses both the stored script and media."""
    renderer = DummyRenderer()
    item = _clip_item("sess_001")
    signals = _attach_queue(renderer, [item])

    first = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    second = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert len(renderer.llm_prompts) == 1
    assert renderer.tts_texts == ["Good evening, it is warm out."]
    assert first.path == second.path
    assert item.extra_attributes[ATTR_RENDERED_TEXT] == "Good evening, it is warm out."
    assert signals == [True]


async def test_concurrent_renders_call_the_llm_once() -> None:
    """Two simultaneous requests for one clip render a single script."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])

    await asyncio.gather(
        renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT),
        renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT),
    )

    assert len(renderer.llm_prompts) == 1


async def test_concurrent_renders_mint_the_clip_only_once() -> None:
    """Three simultaneous requests for one clip share a single minted TTS render."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])

    results = await asyncio.gather(
        renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT),
        renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT),
        renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT),
    )

    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message.assert_awaited_once()
    assert len({result.path for result in results}) == 1


async def test_cached_media_remints_once_it_expires() -> None:
    """A render requested after the cache window elapses mints a fresh clip."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    cached = cast("Any", renderer)._media_cache["sess_001"]
    cached.minted_at -= cached.lifetime + 1

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    assert engine.provider.get_tts_message.await_count == 2


async def test_a_late_cache_hit_expires_with_the_media_it_serves() -> None:
    """A hit late in the window hands out the media's remaining life, not a fresh window."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    cached = cast("Any", renderer)._media_cache["sess_001"]
    cached.minted_at -= cached.lifetime - 15

    late = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    assert engine.provider.get_tts_message.await_count == 1
    assert 14 <= late.expiration <= 15


async def test_a_cache_hit_with_no_useful_life_left_remints() -> None:
    """A hit in the last seconds of the window mints again instead of serving a dying url."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    cached = cast("Any", renderer)._media_cache["sess_001"]
    cached.minted_at -= cached.lifetime - 2

    fresh = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    assert engine.provider.get_tts_message.await_count == 2
    assert fresh.expiration == CLIP_COPY_LIFETIME


async def test_expired_cache_entries_are_pruned_on_the_next_mint() -> None:
    """Minting a clip drops the entries whose urls died, so the cache cannot grow forever."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001"), _clip_item("sess_002")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    media_cache = cast("Any", renderer)._media_cache
    media_cache["sess_001"].minted_at -= media_cache["sess_001"].lifetime + 1
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert set(media_cache) == {"sess_002"}


async def test_render_tts_media_passes_the_locale_as_language() -> None:
    """The DJ script's locale reaches the TTS engine as a hyphenated language code."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message.assert_awaited_once_with(
        "Good evening, it is warm out.", language="en-US", engine_id="tts.cloud", options={}
    )


async def test_render_tts_media_falls_back_without_language_on_rejection() -> None:
    """An engine that rejects the requested language is retried once without it."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])
    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message = AsyncMock(
        side_effect=[
            TTSLanguageNotSupportedError(
                "TTS engine 'tts.cloud' does not support language 'en-US'"
            ),
            SimpleNamespace(
                path="http://example.test/api/tts_proxy/abc123.mp3",
                audio_format=AudioFormat(content_type=ContentType.MP3),
                verify_ssl=True,
            ),
        ]
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.copied_urls == ["http://example.test/api/tts_proxy/abc123.mp3"]
    assert streamdetails.path == "/media/copies/ma_ai_radio_clip_1.wav"
    assert engine.provider.get_tts_message.await_count == 2
    first_call, second_call = engine.provider.get_tts_message.await_args_list
    assert first_call.kwargs["language"] == "en-US"
    assert second_call.kwargs["language"] is None


async def test_render_tts_media_does_not_retry_after_a_timeout_style_failure() -> None:
    """A structured MusicAssistantError is not a language rejection, so it skips the retry."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    _attach_queue(renderer, [_clip_item("sess_001")])
    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message = AsyncMock(
        side_effect=MusicAssistantError("engine did not respond within 5s")
    )

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine.provider.get_tts_message.assert_awaited_once()


async def test_clip_is_found_by_scanning_every_queue() -> None:
    """Every queue is a candidate, so the clip is located wherever it is persisted."""
    renderer = DummyRenderer()
    _attach_queues(
        renderer,
        {"player_a": [], "player_b": [_clip_item("sess_001", queue_id="player_b")]},
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.item_id == "sess_001"


async def test_unknown_clip_raises_media_not_found() -> None:
    """A clip id that is not in any queue is reported as missing media."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_999", MediaType.SOUND_EFFECT)


async def test_clip_without_prompt_raises_media_not_found() -> None:
    """A clip whose attributes were lost is reported as missing media."""
    renderer = DummyRenderer()
    item = _clip_item("sess_001")
    item.extra_attributes.pop(ATTR_PROMPT)
    _attach_queue(renderer, [item])

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)


async def test_llm_failure_raises_media_not_found() -> None:
    """An LLM failure surfaces as missing media so the core skips the clip."""
    renderer = DummyRenderer()
    renderer.fail_generation = True
    _attach_queue(renderer, [_clip_item("sess_001")])

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)


async def test_generation_failure_logs_the_skip(caplog: pytest.LogCaptureFixture) -> None:
    """A clip that fails to generate is skipped and logged, without failing the run."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])
    renderer.fail_generation = True

    with caplog.at_level(logging.WARNING), pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert any("failed to generate" in message for message in caplog.messages)


async def test_tts_failure_raises_media_not_found_and_logs_the_skip(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A TTS failure surfaces as missing media and is logged."""

    class UnspeakableRenderer(DummyRenderer):
        async def _render_tts_media(
            self,
            text: str,
            engine: TTSEngine,
            language: str | None = None,
            options: dict[str, Any] | None = None,
        ) -> tuple[str, StreamType, AudioFormat, bool]:
            raise RuntimeError("tts down")

    renderer = UnspeakableRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])

    with caplog.at_level(logging.WARNING), pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert any("failed TTS" in message for message in caplog.messages)


class NoWeatherRenderer(DummyRenderer):
    """Renderer whose weather fetch always fails, leaving deferred weather tokens empty."""

    async def _prepare_weather_tokens(self) -> dict[str, str]:
        self.weather_calls += 1
        return {}


async def test_weather_required_clip_is_skipped_when_weather_is_unavailable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A weather-required clip with no forecast data is skipped instead of airing a guess."""
    renderer = NoWeatherRenderer()
    item = _clip_item("sess_001")
    item.extra_attributes[ATTR_WEATHER_REQUIRED] = True
    _attach_queue(renderer, [item])

    with caplog.at_level(logging.WARNING), pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert any("weather data unavailable" in message for message in caplog.messages)
    assert renderer.llm_prompts == []


async def test_non_weather_required_clip_renders_with_no_data_instruction() -> None:
    """A non-weather-required clip still airs, told to leave the forecast out rather than guess."""
    renderer = NoWeatherRenderer()
    item = _clip_item("sess_001")
    item.extra_attributes[ATTR_WEATHER_REQUIRED] = False
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert NO_WEATHER_DATA_INSTRUCTION in renderer.llm_prompts[0]
    assert "<weather_hourly>" not in renderer.llm_prompts[0]


async def test_missing_weather_required_attribute_defaults_to_not_required() -> None:
    """An older queue item with no weather_required attribute must not be treated as required."""
    renderer = NoWeatherRenderer()
    item = _clip_item("sess_001")
    assert ATTR_WEATHER_REQUIRED not in item.extra_attributes
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert NO_WEATHER_DATA_INSTRUCTION in renderer.llm_prompts[0]


async def test_probe_failure_is_not_fatal() -> None:
    """A failed duration probe yields streamdetails without a duration."""

    class UnprobableRenderer(DummyRenderer):
        async def _probe_duration(self, path: str, verify_ssl: bool = True) -> int | None:
            return None

    renderer = UnprobableRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.duration is None


class RealProbeRenderer(DummyRenderer):
    """Harness that exercises the mixin's real duration probe instead of the stub."""

    _probe_duration = AIRadioRenderMixin._probe_duration


def _failing_probe(message: str, monkeypatch: pytest.MonkeyPatch) -> RealProbeRenderer:
    """Build a renderer whose duration probe fails with the given ffprobe message."""

    async def _raise(*_args: Any, **_kwargs: Any) -> AudioTags:
        raise InvalidDataError(message)

    monkeypatch.setattr("music_assistant.providers.ai_radio.rendering.async_parse_tags", _raise)
    renderer = RealProbeRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])
    return renderer


@pytest.mark.parametrize(
    "server_error",
    ["Server returned 5XX Server Error reply", "HTTP error 500 Internal Server Error"],
)
async def test_tts_server_error_fails_the_clip_with_an_actionable_message(
    server_error: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An engine that hands out a URL it cannot render fails the clip, not the playback."""
    renderer = _failing_probe(
        f"Unable to retrieve info for http://ha.invalid/api/tts_proxy/1.mp3 ({server_error})",
        monkeypatch,
    )

    with caplog.at_level(logging.WARNING), pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "Check the logs of the TTS engine" in caplog.text
    # the hint is a guess, so the whole probe message travels with it - the url included,
    # since that is what tells a failing engine apart from a failing tts server behind it
    assert "http://ha.invalid/api/tts_proxy/1.mp3" in caplog.text
    assert server_error in caplog.text


async def test_unmeasurable_clip_still_plays(monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe that only fails to measure the audio leaves the clip playable."""
    renderer = _failing_probe(
        "Unable to retrieve info for http://ha.invalid/api/tts_proxy/1.mp3 "
        "(Invalid or unsupported media file)",
        monkeypatch,
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.duration is None


def _dj_clip_item(session_id: str, index: int, **overrides: Any) -> QueueItem:
    """Build a queue item for a pending clip of the given queue DJ session, hosted by rick."""
    item = _clip_item(
        f"{session_id}_{index:03d}",
        **{ATTR_SESSION_ID: session_id, ATTR_HOST_ID: "rick", **overrides},
    )
    item.extra_attributes[ATTR_QUEUE_DJ] = True
    return item


def _failing_dj_renderer(clips: int, **overrides: Any) -> tuple[DummyRenderer, DJQueueState]:
    """Build a renderer whose TTS engine fails, with the given number of pending DJ clips."""
    renderer = DummyRenderer()
    renderer.fail_tts = True
    state = DJQueueState(queue_id="player_a", host_id="rick", dj_session_id="djlive")
    renderer._dj_queues = {"player_a": state}
    _attach_queue(
        renderer, [_dj_clip_item("djlive", index, **overrides) for index in range(1, clips + 1)]
    )
    return renderer, state


async def _fail_renders(renderer: DummyRenderer, *clip_ids: str) -> None:
    """Request each of the given clips, every one of them failing to render."""
    for clip_id in clip_ids:
        with pytest.raises(MediaNotFoundError):
            await renderer.get_stream_details(clip_id, MediaType.SOUND_EFFECT)


def _pause_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return the messages of the warnings that announce paused breaks."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "pauses the breaks" in record.getMessage()
    ]


async def test_a_failed_clip_is_not_rendered_again() -> None:
    """The player's own request after a failed preload does not render the clip a second time."""
    renderer, state = _failing_dj_renderer(0)
    item = _dj_clip_item("djlive", 1)
    signals = _attach_queue(renderer, [item])

    await _fail_renders(renderer, "djlive_001", "djlive_001")

    assert renderer.llm_calls == 1
    assert len(renderer.tts_texts) == 1
    assert item.available is False
    assert state.render_health.failures == 1
    # one update stores the rendered script, the other publishes the clip as unplayable
    assert signals == [True, True]


async def test_a_request_waiting_behind_a_failed_render_does_not_render_again() -> None:
    """Two simultaneous requests for a clip that fails cost the engines a single attempt."""
    renderer, state = _failing_dj_renderer(1)

    results = await asyncio.gather(
        renderer.get_stream_details("djlive_001", MediaType.SOUND_EFFECT),
        renderer.get_stream_details("djlive_001", MediaType.SOUND_EFFECT),
        return_exceptions=True,
    )

    assert all(isinstance(result, MediaNotFoundError) for result in results)
    assert len(renderer.tts_texts) == 1
    assert state.render_health.failures == 1


@pytest.mark.parametrize(
    ("host_engine", "named_engine"),
    [("", "TTS engine 'engine-x'"), ("tts.rick_voice", "TTS engine 'tts.rick_voice'")],
)
async def test_three_failed_renders_in_a_row_pause_the_breaks(
    host_engine: str, named_engine: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A DJ stops calling the engines after three failures, pauses, and says so once."""
    renderer, state = _failing_dj_renderer(4, **{ATTR_HOST_ID: "rick"})
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": host_engine}}

    with caplog.at_level(logging.DEBUG, logger="tests.ai_radio.rendering"):
        await _fail_renders(renderer, "djlive_001", "djlive_002")
        assert renderer.paused == []
        await _fail_renders(renderer, "djlive_003")
        assert state.render_health.cooling_down(asyncio.get_running_loop().time())
        await _fail_renders(renderer, "djlive_004")

    assert renderer.llm_calls == 3
    assert len(renderer.tts_texts) == 3
    assert renderer.paused == [("player_a", "qi_djlive_003")]
    warnings = _pause_warnings(caplog)
    assert len(warnings) == 1
    assert named_engine in warnings[0]
    assert any(
        record.levelno == logging.DEBUG and "breaks are paused" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("unavailable", "named_engine"),
    [
        # the default stands in for the host's engine and is the one named
        ({"tts.rick_voice"}, "TTS engine 'engine-x'"),
        # nothing resolves, so the engine the host asked for is named
        ({"tts.rick_voice", "engine-x"}, "TTS engine 'tts.rick_voice'"),
    ],
)
async def test_the_pause_names_the_engine_that_resolved(
    unavailable: set[str], named_engine: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The pause names the engine that stood in for the host's, or the host's own when none did."""
    renderer, state = _failing_dj_renderer(3, **{ATTR_HOST_ID: "rick"})
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": "tts.rick_voice"}}
    renderer.unavailable_tts_engines = unavailable

    with caplog.at_level(logging.WARNING, logger="tests.ai_radio.rendering"):
        await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")

    assert state.render_health.cooling_down(asyncio.get_running_loop().time())
    warnings = _pause_warnings(caplog)
    assert len(warnings) == 1
    assert named_engine in warnings[0]


async def test_a_successful_render_resets_the_failure_count() -> None:
    """Failures only pause the breaks when they come in a row."""
    renderer, state = _failing_dj_renderer(5)

    await _fail_renders(renderer, "djlive_001", "djlive_002")
    renderer.fail_tts = False
    await renderer.get_stream_details("djlive_003", MediaType.SOUND_EFFECT)
    assert state.render_health.failures == 0
    renderer.fail_tts = True
    await _fail_renders(renderer, "djlive_004", "djlive_005")

    assert state.render_health.failures == 2
    assert not state.render_health.cooling_down(asyncio.get_running_loop().time())


async def test_ai_and_tts_failures_count_alike(caplog: pytest.LogCaptureFixture) -> None:
    """A failed AI query and a failed TTS call both count towards the pause."""
    renderer, state = _failing_dj_renderer(3)
    renderer.fail_tts = False
    renderer.fail_generation = True
    await _fail_renders(renderer, "djlive_001")
    renderer.fail_generation = False
    renderer.fail_tts = True
    await _fail_renders(renderer, "djlive_002")
    renderer.fail_tts = False
    renderer.fail_generation = True

    with caplog.at_level(logging.WARNING, logger="tests.ai_radio.rendering"):
        await _fail_renders(renderer, "djlive_003")

    assert state.render_health.cooling_down(asyncio.get_running_loop().time())
    warnings = _pause_warnings(caplog)
    assert len(warnings) == 1
    assert "AI engine 'engine-x'" in warnings[0]


async def test_a_refused_ai_query_does_not_count_towards_the_pause() -> None:
    """A clip the text engine had no room for is skipped, which is no failure of the engine."""
    renderer, state = _failing_dj_renderer(3)
    renderer.fail_tts = False
    renderer.fail_generation = True
    renderer.generation_error = ResourceBusyError("The AI engine is busy")

    await _fail_renders(renderer, "djlive_001", "djlive_001", "djlive_002", "djlive_003")

    # the clip that was asked for twice was not tried again
    assert renderer.llm_calls == 3
    assert state.render_health.failures == 0
    assert renderer.paused == []


async def test_a_failed_generation_names_the_engine_it_resolved(
    caplog: pytest.LogCaptureFixture, resolved_ai_engine: AsyncMock
) -> None:
    """The pause names the engine the setting resolved to, such as the default engine."""
    resolved_ai_engine.return_value = SimpleNamespace(uid="openai--1/gpt")
    renderer, state = _failing_dj_renderer(3)
    renderer.fail_tts = False
    renderer.fail_generation = True

    with caplog.at_level(logging.WARNING, logger="tests.ai_radio.rendering"):
        await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")

    assert state.render_health.cooling_down(asyncio.get_running_loop().time())
    warnings = _pause_warnings(caplog)
    assert len(warnings) == 1
    assert "AI engine 'openai--1/gpt'" in warnings[0]


async def test_a_failure_after_the_cool_down_restarts_it(caplog: pytest.LogCaptureFixture) -> None:
    """Once the cool-down is over one render is tried, and its failure pauses the breaks again."""
    renderer, state = _failing_dj_renderer(4)
    loop = asyncio.get_running_loop()

    with caplog.at_level(logging.WARNING, logger="tests.ai_radio.rendering"):
        await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")
        state.render_health.cooldown_until = loop.time() - 1
        await _fail_renders(renderer, "djlive_004")

    assert renderer.llm_calls == 4
    assert state.render_health.cooling_down(loop.time())
    assert len(_pause_warnings(caplog)) == 2
    assert [item_id for _queue_id, item_id in renderer.paused] == ["qi_djlive_003", "qi_djlive_004"]


def test_a_late_result_during_the_cool_down_leaves_it_alone() -> None:
    """A render that was in flight when the pause started neither extends nor ends the pause."""
    health = RenderHealth()
    assert [health.record_failure(100.0) for _ in range(3)] == [False, False, True]
    paused_until = health.cooldown_until

    assert health.record_failure(105.0) is False
    assert health.failures == 4
    assert health.cooldown_until == paused_until
    health.record_success(110.0)
    assert health.failures == 4
    assert health.cooldown_until == paused_until
    # once the pause is over the next render decides: a failure starts a new pause, a
    # success lifts it
    assert paused_until is not None
    assert health.record_failure(paused_until) is True
    restarted_until = health.cooldown_until
    assert restarted_until is not None
    assert restarted_until > paused_until
    health.record_success(restarted_until)
    assert health.failures == 0
    assert health.cooldown_until is None


async def test_a_success_after_the_cool_down_lifts_it() -> None:
    """Once the cool-down is over a render that succeeds lets the DJ render freely again."""
    renderer, state = _failing_dj_renderer(4)
    await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")
    state.render_health.cooldown_until = asyncio.get_running_loop().time() - 1
    renderer.fail_tts = False

    await renderer.get_stream_details("djlive_004", MediaType.SOUND_EFFECT)

    assert renderer.llm_calls == 4
    assert state.render_health.failures == 0
    assert state.render_health.cooldown_until is None


async def test_the_queue_update_of_the_pausing_failure_finds_the_dj_paused() -> None:
    """The DJ replan that the mark's queue update starts sees the cool-down already in place."""
    renderer, state = _failing_dj_renderer(3)
    loop = asyncio.get_running_loop()
    paused_at_update: list[bool] = []

    def _record_pause_state(*_args: Any, **_kwargs: Any) -> None:
        paused_at_update.append(state.render_health.cooling_down(loop.time()))

    cast("Any", renderer).mass.player_queues.signal_update = _record_pause_state

    await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")

    assert paused_at_update[-1] is True


async def test_a_clip_left_by_an_earlier_dj_session_counts_against_the_live_dj() -> None:
    """A clip persisted by the DJ session before a restart talks through the same engines."""
    renderer, state = _failing_dj_renderer(0)
    _attach_queue(renderer, [_dj_clip_item("djold", index) for index in range(1, 4)])

    await _fail_renders(renderer, "djold_001", "djold_002", "djold_003")

    assert state.render_health.cooling_down(asyncio.get_running_loop().time())
    assert renderer.paused == [("player_a", "qi_djold_003")]


async def test_a_clip_of_a_host_switched_away_mid_render_counts_nowhere() -> None:
    """A clip of the previous host, still rendering after a switch, leaves the new host alone."""
    renderer, state = _failing_dj_renderer(0)
    _attach_queue(
        renderer,
        [_dj_clip_item("djold", index, **{ATTR_HOST_ID: "daisy"}) for index in range(1, 4)],
    )

    await _fail_renders(renderer, "djold_001", "djold_002", "djold_003")

    assert state.render_health.failures == 0
    assert renderer.paused == []


async def test_a_clip_on_a_queue_without_a_dj_counts_nowhere() -> None:
    """A queue that runs no DJ has no failure bookkeeping, so its clips are never paused."""
    renderer, _state = _failing_dj_renderer(3)
    renderer._dj_queues = {}

    await _fail_renders(renderer, "djlive_001", "djlive_002", "djlive_003")

    assert renderer.llm_calls == 3
    assert renderer.paused == []


async def test_generate_script_uses_host_instructions() -> None:
    """The prompt sent to the LLM carries the resolved host's persona instructions."""
    renderer = DummyRenderer()
    renderer._hosts = {"rick": {"id": "rick", "instructions": "Persona text.", "tts_engine": ""}}
    captured: dict[str, str] = {}

    async def fake_generate_text(
        instructions: str,
        prompt: str,  # noqa: ARG001
        web_mode: str,  # noqa: ARG001
        language: str | None = None,  # noqa: ARG001
    ) -> str:
        captured["instructions"] = instructions
        return "script"

    cast("Any", renderer)._generate_text = fake_generate_text
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick", ATTR_PROMPT: "p"})
    _attach_queue(renderer, [item])

    text = await renderer._generate_script(item, "p", "clip_1")

    assert text == "script"
    assert captured["instructions"] == "Persona text."


async def test_generate_script_falls_back_to_default_instructions() -> None:
    """A clip whose host is gone by render time still generates, using the default persona."""
    renderer = DummyRenderer()
    renderer._hosts = {}
    captured: dict[str, str] = {}

    async def fake_generate_text(
        instructions: str,
        prompt: str,  # noqa: ARG001
        web_mode: str,  # noqa: ARG001
        language: str | None = None,  # noqa: ARG001
    ) -> str:
        # mirrors the empty-to-default fallback the real _generate_text applies (runtime.py)
        captured["instructions"] = instructions.strip() or DEFAULT_LLM_INSTRUCTIONS
        return "script"

    cast("Any", renderer)._generate_text = fake_generate_text
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "gone", ATTR_PROMPT: "p"})
    _attach_queue(renderer, [item])

    await renderer._generate_script(item, "p", "clip_1")

    assert captured["instructions"] == DEFAULT_LLM_INSTRUCTIONS


async def test_generate_script_forwards_the_hosts_language() -> None:
    """The host's configured language reaches _generate_text, ready to override the locale."""
    renderer = DummyRenderer()
    renderer._hosts = {
        "rick": {
            "id": "rick",
            "instructions": "Persona text.",
            "tts_engine": "",
            "language": "fr_FR",
        }
    }
    captured: dict[str, str | None] = {}

    async def fake_generate_text(
        instructions: str,  # noqa: ARG001
        prompt: str,  # noqa: ARG001
        web_mode: str,  # noqa: ARG001
        language: str | None = None,
    ) -> str:
        captured["language"] = language
        return "script"

    cast("Any", renderer)._generate_text = fake_generate_text
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick", ATTR_PROMPT: "p"})
    _attach_queue(renderer, [item])

    await renderer._generate_script(item, "p", "clip_1")

    assert captured["language"] == "fr_FR"


async def test_generate_script_forwards_empty_language_when_host_has_none() -> None:
    """A host with no configured language forwards an empty string, not None."""
    renderer = DummyRenderer()
    renderer._hosts = {"rick": {"id": "rick", "instructions": "Persona text.", "tts_engine": ""}}
    captured: dict[str, str | None] = {}

    async def fake_generate_text(
        instructions: str,  # noqa: ARG001
        prompt: str,  # noqa: ARG001
        web_mode: str,  # noqa: ARG001
        language: str | None = None,
    ) -> str:
        captured["language"] = language
        return "script"

    cast("Any", renderer)._generate_text = fake_generate_text
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick", ATTR_PROMPT: "p"})
    _attach_queue(renderer, [item])

    await renderer._generate_script(item, "p", "clip_1")

    assert captured["language"] == ""


async def test_render_tts_media_prefers_the_hosts_language_over_the_locale() -> None:
    """A host's configured language reaches the TTS engine, overriding the server locale."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": "", "language": "fr_FR"}}
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "rick"})])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message.assert_awaited_once_with(
        "Good evening, it is warm out.", language="fr-FR", engine_id="tts.cloud", options={}
    )


async def test_render_tts_media_falls_back_to_locale_when_host_language_is_empty() -> None:
    """A host with no configured language falls back to the server locale for the TTS call."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": ""}}
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "rick"})])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message.assert_awaited_once_with(
        "Good evening, it is warm out.", language="en-US", engine_id="tts.cloud", options={}
    )


async def test_resolve_deferred_placeholders_skips_weather_without_token() -> None:
    """A prompt with no weather placeholder never triggers a weather fetch."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [])

    values = await renderer._resolve_deferred_placeholders(
        "Just plain text, no tokens.", _clip_item("sess_001")
    )

    assert renderer.weather_calls == 0
    assert values["<weather_hourly>"] == ""
    assert values["<weather_daily>"] == ""


async def test_resolve_deferred_placeholders_timestamp_spells_out_weekday() -> None:
    """The <timestamp> value names the weekday so the LLM never has to derive it."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [])

    values = await renderer._resolve_deferred_placeholders(
        "Just plain text, no tokens.", _clip_item("sess_001")
    )

    assert "Thursday" in values["<timestamp>"]
    assert "July" in values["<timestamp>"]


async def test_mint_clip_media_resolves_host_tts_engine() -> None:
    """A clip whose host declares a tts_engine reaches _get_tts_engine with that override."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": "tts.rick_voice"}}
    cast("Any", renderer).mass = SimpleNamespace(metadata=SimpleNamespace(locale="en_US"))
    _attach_normalization(renderer)
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick"})

    await renderer._mint_clip_media(item, "hello world", "clip_1")

    cast("Any", renderer)._get_tts_engine.assert_awaited_once_with("tts.rick_voice")


async def test_mint_clip_media_forwards_the_hosts_options() -> None:
    """A host's configured TTS options are forwarded into the render call."""
    renderer = DummyRenderer()
    renderer._hosts = {
        "rick": {
            "id": "rick",
            "tts_engine": "",
            "options": {"voice": "en_US-lessac-medium", "length_scale": 1.2},
        }
    }
    cast("Any", renderer).mass = SimpleNamespace(metadata=SimpleNamespace(locale="en_US"))
    _attach_normalization(renderer)
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick"})

    await renderer._mint_clip_media(item, "hello world", "clip_1")

    assert renderer.tts_options == [{"voice": "en_US-lessac-medium", "length_scale": 1.2}]


async def test_mint_clip_media_sends_no_options_for_a_host_without_any() -> None:
    """A host with no configured options forwards an empty dict, not None."""
    renderer = DummyRenderer()
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": ""}}
    cast("Any", renderer).mass = SimpleNamespace(metadata=SimpleNamespace(locale="en_US"))
    _attach_normalization(renderer)
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "rick"})

    await renderer._mint_clip_media(item, "hello world", "clip_1")

    assert renderer.tts_options == [{}]


async def test_render_tts_media_forwards_the_hosts_tts_options() -> None:
    """A host's configured TTS options reach the engine's get_tts_message call."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    renderer._hosts = {
        "rick": {
            "id": "rick",
            "tts_engine": "",
            "options": {"voice": "en_US-lessac-medium", "length_scale": 1.2},
        }
    }
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "rick"})])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message.assert_awaited_once_with(
        "Good evening, it is warm out.",
        language="en-US",
        engine_id="tts.cloud",
        options={"voice": "en_US-lessac-medium", "length_scale": 1.2},
    )


async def test_render_tts_media_streams_a_url_over_http() -> None:
    """A TTS engine returning a proxy URL yields an HTTP stream with the MP3 default format."""
    renderer = _tts_renderer("http://example.test/api/tts_proxy/abc123.mp3")
    engine = cast("Any", renderer)._get_tts_engine.return_value

    path, stream_type, audio_format, verify_ssl = await renderer._render_tts_media(
        "hello world", engine
    )

    assert path == "http://example.test/api/tts_proxy/abc123.mp3"
    assert stream_type == StreamType.HTTP
    assert audio_format.content_type == ContentType.MP3
    # the engine's own certificate setting travels with the clip
    assert verify_ssl is False
    # the provider-scoped engine.id, never engine.uid, and never omitted
    engine.provider.get_tts_message.assert_awaited_once_with(
        "hello world", language=None, engine_id="tts.cloud", options=None
    )


async def test_render_tts_media_streams_a_local_file_from_disk(tmp_path: Path) -> None:
    """A TTS engine that renders to disk is played as a local file rather than fetched."""
    clip = tmp_path / "section.mp3"
    clip.write_bytes(b"")
    renderer = _tts_renderer(str(clip))
    _attach_queue(renderer, [_clip_item("sess_001")])
    engine = cast("Any", renderer)._get_tts_engine.return_value

    path, stream_type, _, _ = await renderer._render_tts_media("hello world", engine)

    assert path == str(clip)
    assert stream_type == StreamType.LOCAL_FILE


async def test_render_tts_media_keeps_a_declared_audio_format(tmp_path: Path) -> None:
    """A TTS engine that declares its own format has it carried into the clip streamdetails."""
    clip = tmp_path / "section.wav"
    clip.write_bytes(b"")
    renderer = _tts_renderer(str(clip), AudioFormat(content_type=ContentType.WAV))
    engine = cast("Any", renderer)._get_tts_engine.return_value

    _, _, audio_format, _ = await renderer._render_tts_media("hello world", engine)

    assert audio_format.content_type == ContentType.WAV


@pytest.mark.parametrize("path", ["", "section.mp3", "/does/not/exist.mp3"])
async def test_render_tts_media_rejects_an_unplayable_path(path: str) -> None:
    """A path that is neither a URL nor an existing file fails loudly instead of degrading."""
    renderer = _tts_renderer(path)
    engine = cast("Any", renderer)._get_tts_engine.return_value

    with pytest.raises(InvalidDataError, match="unusable stream path"):
        await renderer._render_tts_media("hello world", engine)


async def test_render_tts_media_gives_up_on_a_stalled_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled TTS engine fails the clip instead of pinning the render path."""
    monkeypatch.setattr("music_assistant.helpers.tts.TTS_QUERY_TIMEOUT_SECONDS", 0.01)

    async def _answers_too_late(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        await asyncio.sleep(5)
        return SimpleNamespace(
            path="http://example.test/late.mp3",
            audio_format=AudioFormat(content_type=ContentType.MP3),
        )

    renderer = _tts_renderer("http://example.test/late.mp3")
    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message = AsyncMock(side_effect=_answers_too_late)

    with pytest.raises(MusicAssistantError, match="did not respond within"):
        await renderer._render_tts_media("hello world", engine)


async def test_render_tts_media_reports_an_engine_side_timeout_as_is() -> None:
    """A timeout raised by the TTS engine itself is not reported as our own cap."""
    renderer = _tts_renderer("http://example.test/late.mp3")
    engine = cast("Any", renderer)._get_tts_engine.return_value
    engine.provider.get_tts_message = AsyncMock(side_effect=TimeoutError)

    with pytest.raises(TimeoutError) as error:
        await renderer._render_tts_media("hello world", engine)
    assert "did not respond within" not in str(error.value)


async def test_local_file_clip_yields_local_file_streamdetails(tmp_path: Path) -> None:
    """A disk-rendered clip reaches the core as LOCAL_FILE streamdetails."""
    clip = tmp_path / "section.mp3"
    clip.write_bytes(b"")
    renderer = _tts_renderer(str(clip))
    _attach_queue(renderer, [_clip_item("sess_001")])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.LOCAL_FILE
    assert streamdetails.path == str(clip)


async def test_a_measured_clip_is_lifted_to_the_target_plus_the_boost() -> None:
    """A clip quieter than the levelled music is served through the provider's own chain."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, target=-14, boost=3)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.CUSTOM
    assert streamdetails.decoded_audio_format == TTS_CLIP_PCM_FORMAT
    assert streamdetails.audio_format.content_type == ContentType.WAV
    assert streamdetails.data.gain_db == pytest.approx(7.0)


async def test_the_clip_is_evened_out_and_lifted_before_it_is_limited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The filter chain reaches ffmpeg as speechnorm, then gain, then the peak limiter."""
    captured: dict[str, Any] = {}

    async def fake_ffmpeg_stream(**kwargs: Any) -> AsyncGenerator[bytes]:
        captured.update(kwargs)
        yield b"pcm"

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.get_ffmpeg_stream", fake_ffmpeg_stream
    )
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, target=-14, boost=3)
    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    chunks = [chunk async for chunk in renderer.get_audio_stream(streamdetails)]

    assert chunks == [b"pcm"]
    assert captured["audio_input"] == streamdetails.path
    assert captured["input_format"].content_type == ContentType.WAV
    assert captured["output_format"] == TTS_CLIP_PCM_FORMAT
    assert captured["filter_params"] == [
        TTS_SPEECHNORM_FILTER,
        "volume=7.0dB",
        f"alimiter=limit={TTS_PEAK_CEILING_DB}dB:level=false:latency=true",
    ]


async def test_the_engine_reference_is_measured_once_and_reused() -> None:
    """A second clip from the same voice levels itself against the stored measurement."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001"), _clip_item("sess_002")])
    _attach_normalization(renderer)

    first = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    second = await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert len(renderer.measure_calls) == 1
    assert first.data.gain_db == second.data.gain_db


async def test_a_host_whose_engine_fell_back_shares_the_default_reference() -> None:
    """A host whose engine fell back to the default levels against the default's measurement."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    renderer._hosts = {"rick": {"id": "rick", "tts_engine": "tts.rick_voice"}}
    renderer.unavailable_tts_engines = {"tts.rick_voice"}
    _attach_queue(
        renderer, [_clip_item("sess_001"), _clip_item("sess_002", **{ATTR_HOST_ID: "rick"})]
    )
    _attach_normalization(renderer)

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert len(renderer.measure_calls) == 1


async def test_a_short_clip_levels_itself_but_never_becomes_the_reference() -> None:
    """A clip of a few words is too thin a sample to speak for the rest of the engine."""

    class BriefRenderer(DummyRenderer):
        async def _probe_duration(self, path: str, verify_ssl: bool = True) -> int | None:
            return MIN_LOUDNESS_REFERENCE_SECONDS - 1

    renderer = BriefRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001"), _clip_item("sess_002")])
    _attach_normalization(renderer)

    first = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert first.stream_type == StreamType.CUSTOM
    assert len(renderer.measure_calls) == 2
    assert cast("Any", renderer)._engine_loudness == {}


async def test_clip_plays_untouched_when_the_queue_does_not_normalize() -> None:
    """With the music unlevelled there is nothing to match, so the clip airs as rendered."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, enabled=False)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.LOCAL_FILE
    assert streamdetails.decoded_audio_format is None
    assert streamdetails.data is None


async def test_clip_plays_untouched_when_it_could_not_be_measured() -> None:
    """A failed measurement leaves the clip playable at its own level."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.measure_calls
    assert streamdetails.stream_type == StreamType.LOCAL_FILE
    assert streamdetails.data is None


async def test_a_clip_above_the_wanted_level_is_trimmed_back_down() -> None:
    """The trim runs in either direction, so a loud voice is brought down to the target."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -8.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, target=-14, boost=3)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.CUSTOM
    assert streamdetails.data.gain_db == pytest.approx(-3.0)


async def test_the_levelled_clip_does_not_hand_out_the_shared_pcm_format() -> None:
    """Core writes what ffmpeg reports onto this format, so it may not be the shared one."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.decoded_audio_format == TTS_CLIP_PCM_FORMAT
    assert streamdetails.decoded_audio_format is not TTS_CLIP_PCM_FORMAT


# verbatim ffmpeg 9.0 output, so the parsing this depends on is covered for real
FFMPEG_EBUR128_OUTPUT = b"""[Parsed_ebur128_1 @ 0x772ec509c0] Summary:

  Integrated loudness:
    I:         -18.4 LUFS
    Threshold: -28.4 LUFS

  Loudness range:
    LRA:         0.0 LU
    Threshold:   0.0 LUFS
    LRA low:     0.0 LUFS
    LRA high:    0.0 LUFS
[out#0/null @ 0x772ec50180] video:0KiB audio:77KiB subtitle:0KiB other streams:0KiB
size=N/A time=00:00:01.63 bitrate=N/A speed= 415x elapsed=0:00:00.00
"""


async def test_the_measurement_reads_the_level_out_of_ffmpegs_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine reference comes from ebur128's summary of the rendered clip."""
    captured: dict[str, Any] = {}

    async def fake_check_output(*args: str, **_kwargs: Any) -> tuple[int, bytes]:
        captured["args"] = args
        return 0, FFMPEG_EBUR128_OUTPUT

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.check_output", fake_check_output
    )
    renderer = DummyRenderer()

    loudness = await AIRadioRenderMixin._measure_loudness(renderer, "http://ha.invalid/clip.mp3")

    assert loudness == -18.4
    assert "http://ha.invalid/clip.mp3" in captured["args"]
    # the reading has to come from behind speechnorm, or the gain corrects for a level
    # that never reaches it
    assert f"{TTS_SPEECHNORM_FILTER},ebur128=framelog=verbose" in captured["args"]


async def test_a_silent_clip_has_no_level_to_correct_against(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ebur128 reports its -70 LUFS gate for silence, which is no measurement."""
    silent = FFMPEG_EBUR128_OUTPUT.replace(b"I:         -18.4 LUFS", b"I:         -70.0 LUFS")

    async def fake_check_output(*_args: str, **_kwargs: Any) -> tuple[int, bytes]:
        return 0, silent

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.check_output", fake_check_output
    )
    renderer = DummyRenderer()

    assert (
        await AIRadioRenderMixin._measure_loudness(renderer, "http://ha.invalid/clip.mp3") is None
    )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize(
    ("source", "seconds", "measured"),
    [
        ("sine=frequency=220:sample_rate=24000", 1.0, True),
        ("sine=frequency=220:sample_rate=24000", 0.3, False),
        ("anullsrc=r=24000:cl=mono", 3.0, False),
    ],
    ids=["one_second_of_speech_level", "shorter_than_a_gating_block", "silence"],
)
async def test_the_measurement_runs_on_real_audio(
    tmp_path: Path, source: str, seconds: float, *, measured: bool
) -> None:
    """Ffmpeg accepts the filter chain and a clip without a gated block yields no level."""
    clip = tmp_path / "clip.wav"
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-t", str(seconds), str(clip)
    )
    assert await process.wait() == 0
    renderer = DummyRenderer()

    loudness = await AIRadioRenderMixin._measure_loudness(renderer, str(clip))

    assert (loudness is not None) is measured
    if measured:
        assert loudness is not None
        assert -40 < loudness < 0


async def test_a_failed_measurement_leaves_the_level_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ffmpeg run that did not succeed yields no reference rather than a wrong one."""

    async def fake_check_output(*_args: str, **_kwargs: Any) -> tuple[int, bytes]:
        return 1, b"ffmpeg: Invalid data found when processing input"

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.check_output", fake_check_output
    )
    renderer = DummyRenderer()

    assert (
        await AIRadioRenderMixin._measure_loudness(renderer, "http://ha.invalid/clip.mp3") is None
    )


async def test_clip_plays_untouched_when_tracks_are_not_normalized() -> None:
    """The queue switch alone does not mean the music around the clip is levelled."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, tracks_mode=VolumeNormalizationMode.DISABLED.value)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.LOCAL_FILE
    assert streamdetails.data is None


async def test_no_measurement_is_taken_when_the_reading_has_nowhere_to_go() -> None:
    """Measuring costs a fetch and a decode, so a queue that will not use it is not charged."""
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _attach_queue(renderer, [_clip_item("sess_001")])
    _attach_normalization(renderer, enabled=False)

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.measure_calls == []


def _track_item(queue_item_id: str = "qi_track", lrc_lyrics: str | None = None) -> QueueItem:
    """Build a queue item for the record that follows a clip."""
    track = Track(
        item_id="lib_1",
        provider="library",
        name="Song",
        provider_mappings={
            ProviderMapping(item_id="tidal_1", provider_domain="tidal", provider_instance="tidal")
        },
    )
    track.metadata.lrc_lyrics = lrc_lyrics
    return QueueItem(
        queue_id="player_a",
        queue_item_id=queue_item_id,
        name="Song",
        duration=200,
        media_item=track,
    )


def _posting_clip_item() -> QueueItem:
    """Build a pending clip from a section that lets its break carry over."""
    item = _clip_item("sess_001")
    item.extra_attributes[ATTR_ALLOW_POST] = True
    return item


def _resolved(provider: str, item_id: str) -> StreamDetails:
    """Build the stream details of the copy a track resolves to."""
    return StreamDetails(
        provider=provider,
        item_id=item_id,
        audio_format=AudioFormat(content_type=ContentType.FLAC),
    )


def _attach_post(
    renderer: DummyRenderer,
    next_item: QueueItem | None,
    *,
    analysis_onset: float | None = None,
    lyrics: tuple[str | None, str | None] = (None, None),
    flow_mode: bool = True,
    protocol: PlayerProtocol | None = None,
    load_next: QueueItem | Exception | None = None,
) -> tuple[AsyncMock, AsyncMock]:
    """
    Wire the next queue item, how the queue mixes it, its stored analysis and its lyrics.

    The queue streams a flow stream when ``flow_mode`` is set, and its player plays through
    ``protocol``, unknown when None. The queue's load of the next item yields ``load_next``, or
    raises it; by default it is the next item itself, resolved to its own provider mapping.
    """
    mass = cast("Any", renderer).mass
    mass.player_queues.get_next_item = lambda _queue_id, _item_id: next_item

    async def load_next_queue_item(_queue_id: str, _item_id: str) -> QueueItem:
        if isinstance(load_next, Exception):
            raise load_next
        loaded = load_next or next_item
        assert loaded is not None
        if loaded.streamdetails is None:
            mapping = next(iter(cast("Track", loaded.media_item).provider_mappings))
            loaded.streamdetails = _resolved(mapping.provider_instance, mapping.item_id)
        return loaded

    mass.player_queues.load_next_queue_item = AsyncMock(side_effect=load_next_queue_item)
    mass.player_queues.get = lambda queue_id: SimpleNamespace(
        queue_id=queue_id, flow_mode=flow_mode, current_index=None, state=PlaybackState.PLAYING
    )
    mass.player_queues.get_playback_protocol = queue_controller(protocol).get_playback_protocol
    get_vocal_onset = AsyncMock(return_value=analysis_onset)
    mass.streams.audio_analysis = SimpleNamespace(get_vocal_onset=get_vocal_onset)
    get_track_lyrics = AsyncMock(return_value=lyrics)
    mass.metadata.get_track_lyrics = get_track_lyrics
    return get_vocal_onset, get_track_lyrics


async def test_a_posting_clip_declares_its_overlap_from_the_stored_analysis() -> None:
    """The analysed vocal onset sets how far the break carries over the next track."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, get_track_lyrics = _attach_post(renderer, _track_item(), analysis_onset=6.0)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=5.6, next_queue_item_id="qi_track")
    load_next_queue_item = cast("Any", renderer).mass.player_queues.load_next_queue_item
    load_next_queue_item.assert_awaited_once_with("player_a", "qi_sess_001")
    get_vocal_onset.assert_awaited_once_with("tidal_1", "tidal")
    get_track_lyrics.assert_awaited_once()


@pytest.mark.parametrize(
    ("effects", "onset", "expected"),
    [
        pytest.param({"post_gap_seconds": 1.5}, 6.0, 4.5, id="the host's gap to the singing"),
        pytest.param({"post_max_seconds": 3}, 6.0, 3.0, id="the host's longest stretch"),
        pytest.param({"post_gap_seconds": 3}, 4.0, None, id="a gap that leaves too little"),
    ],
)
async def test_the_host_sets_how_a_break_carries_over(
    effects: dict[str, Any], onset: float, expected: float | None
) -> None:
    """A host's distance to the singing and its longest stretch shape the overlap."""
    renderer = DummyRenderer()
    _host_with_effects(renderer, **effects)
    clip = _posting_clip_item()
    clip.extra_attributes[ATTR_HOST_ID] = "mika"
    _attach_queue(renderer, [clip])
    _attach_post(renderer, _track_item(), analysis_onset=onset)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    overlap = streamdetails.tail_overlap
    assert (overlap.duration if overlap else None) == expected


async def test_the_analysis_is_read_for_the_copy_that_streams() -> None:
    """The queue's load keeps valid streamdetails, and they name the copy whose analysis is read."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    next_item = _track_item()
    next_item.streamdetails = _resolved("qobuz", "qobuz_1")
    get_vocal_onset, _ = _attach_post(renderer, next_item, analysis_onset=4.0)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is not None
    assert streamdetails.tail_overlap.duration == 3.6
    get_vocal_onset.assert_awaited_once_with("qobuz_1", "qobuz")
    load_next_queue_item = cast("Any", renderer).mass.player_queues.load_next_queue_item
    load_next_queue_item.assert_awaited_once_with("player_a", "qi_sess_001")


async def test_the_queue_resolves_the_next_track_before_its_analysis_is_read() -> None:
    """A track without streamdetails is loaded first, so its mappings never pick the copy."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    resolved = _track_item()
    resolved.streamdetails = _resolved("qobuz", "qobuz_1")
    get_vocal_onset, _ = _attach_post(
        renderer, _track_item(), analysis_onset=4.0, load_next=resolved
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=3.6, next_queue_item_id="qi_track")
    get_vocal_onset.assert_awaited_once_with("qobuz_1", "qobuz")


async def test_the_post_follows_the_track_the_queue_loads_past_an_unplayable_one() -> None:
    """When the queue moves past a track it cannot play, the post targets the one it loaded."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, _ = _attach_post(
        renderer, _track_item(), analysis_onset=6.0, load_next=_track_item("qi_track_2")
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=5.6, next_queue_item_id="qi_track_2")
    get_vocal_onset.assert_awaited_once_with("tidal_1", "tidal")


async def test_a_post_is_skipped_when_the_next_track_cannot_be_loaded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A next track the queue cannot load gets no post, and no lyrics are looked up for it."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, get_track_lyrics = _attach_post(
        renderer,
        _track_item(),
        analysis_onset=6.0,
        load_next=QueueEmpty("No more (playable) tracks left in the queue."),
    )

    with caplog.at_level(logging.INFO, logger="tests.ai_radio.rendering"):
        streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is None
    get_vocal_onset.assert_not_awaited()
    get_track_lyrics.assert_not_awaited()
    assert any("the next track could not be loaded" in r.getMessage() for r in caplog.records)


async def test_a_post_is_skipped_when_loading_the_next_track_takes_too_long(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A load that outlasts its budget is given up on, so the clip can still air on time."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, get_track_lyrics = _attach_post(renderer, _track_item(), analysis_onset=6.0)

    async def _slow_load(_queue_id: str, _item_id: str) -> QueueItem:
        await asyncio.sleep(5)
        raise AssertionError("the load should have been given up on")

    mass = cast("Any", renderer).mass
    mass.player_queues.load_next_queue_item = AsyncMock(side_effect=_slow_load)
    monkeypatch.setattr("music_assistant.providers.ai_radio.rendering.POST_LOAD_TIMEOUT", 0.01)

    with caplog.at_level(logging.INFO, logger="tests.ai_radio.rendering"):
        streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is None
    get_vocal_onset.assert_not_awaited()
    get_track_lyrics.assert_not_awaited()
    assert any("loading the next track took longer" in r.getMessage() for r in caplog.records)


async def test_a_post_is_skipped_when_the_item_that_plays_next_is_not_a_track(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When the queue moves past an unplayable track onto another clip, nothing is posted."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, _ = _attach_post(
        renderer, _track_item(), analysis_onset=6.0, load_next=_clip_item("sess_002")
    )

    with caplog.at_level(logging.INFO, logger="tests.ai_radio.rendering"):
        streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is None
    get_vocal_onset.assert_not_awaited()
    assert any("is not a track" in r.getMessage() for r in caplog.records)


async def test_synced_lyrics_time_the_post_when_the_analysis_has_nothing() -> None:
    """Without an analysed onset, the first sung lyric line times the post."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _, get_track_lyrics = _attach_post(
        renderer, _track_item(), lyrics=(None, "[00:04.00]Hello there")
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=3.6, next_queue_item_id="qi_track")
    get_track_lyrics.assert_awaited_once()


@pytest.mark.parametrize(
    ("analysis_onset", "lrc_lyrics", "overlap"),
    [
        # the analysis hears a voice at the very start: the lyrics lead, and the post airs
        (0.0, "[00:07.00]Hello there", 6.6),
        # the analysis is earlier than the lyrics: the lyrics lead
        (2.0, "[00:07.00]Hello there", 6.6),
        # the analysis is later, but not by more than the lead: the lyrics still lead
        (7.0, "[00:04.00]Hello there", 3.6),
        # exactly the lead later is not more than it: the lyrics still lead
        (9.0, "[00:04.00]Hello there", 3.6),
        # the analysis is clearly later: it replaces the lyric onset
        (8.0, "[00:02.00]Hello there", 7.6),
    ],
)
async def test_the_lyric_onset_leads_unless_the_analysis_hears_the_vocal_clearly_later(
    analysis_onset: float, lrc_lyrics: str, overlap: float
) -> None:
    """With both sources, the lyric onset times the post unless the analysis is clearly later."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, get_track_lyrics = _attach_post(
        renderer, _track_item(lrc_lyrics=lrc_lyrics), analysis_onset=analysis_onset
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(
        duration=overlap, next_queue_item_id="qi_track"
    )
    get_vocal_onset.assert_awaited_once_with("tidal_1", "tidal")
    # stored synced lyrics need no lookup
    get_track_lyrics.assert_not_awaited()


async def test_the_analysis_times_the_post_when_the_lyrics_lookup_fails() -> None:
    """A failed lyrics lookup leaves the analysed onset to time the post."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _, get_track_lyrics = _attach_post(renderer, _track_item(), analysis_onset=6.0)
    get_track_lyrics.side_effect = MusicAssistantError("lyrics provider unavailable")

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=5.6, next_queue_item_id="qi_track")
    get_track_lyrics.assert_awaited_once()


async def test_the_analysis_times_the_post_when_the_lyrics_lookup_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lyrics lookup that outlasts its budget leaves the analysed onset to time the post."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _, get_track_lyrics = _attach_post(renderer, _track_item(), analysis_onset=6.0)

    async def _slow_lookup(_track: Track) -> tuple[str | None, str | None]:
        await asyncio.sleep(5)
        raise AssertionError("the lookup should have been given up on")

    get_track_lyrics.side_effect = _slow_lookup
    monkeypatch.setattr("music_assistant.providers.ai_radio.rendering.POST_LYRICS_TIMEOUT", 0.01)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap == TailOverlap(duration=5.6, next_queue_item_id="qi_track")
    get_track_lyrics.assert_awaited_once()


async def test_a_repeated_resolve_does_not_look_the_lyrics_up_again() -> None:
    """Every path that resolves the clip gets the same post without a second lookup."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _, get_track_lyrics = _attach_post(
        renderer, _track_item(), lyrics=(None, "[00:04.00]Hello there")
    )

    first = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    second = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert first.tail_overlap == second.tail_overlap
    get_track_lyrics.assert_awaited_once()


async def test_a_post_is_skipped_when_the_playback_method_does_not_mix_tracks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing would mix the overlap on such a player, so the onset is never looked up."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    get_vocal_onset, get_track_lyrics = _attach_post(
        renderer,
        _track_item(),
        analysis_onset=6.0,
        flow_mode=False,
        protocol=playback_protocol(PlaybackMethod.PLAYER_QUEUE, gapless=False),
    )

    with caplog.at_level(logging.INFO, logger="tests.ai_radio.rendering"):
        first = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
        second = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert first.tail_overlap is None
    assert second.tail_overlap is None
    cast("Any", renderer).mass.player_queues.load_next_queue_item.assert_not_awaited()
    get_vocal_onset.assert_not_awaited()
    get_track_lyrics.assert_not_awaited()
    skips = [
        r
        for r in caplog.records
        if "the playback method of the player does not mix tracks" in r.getMessage()
    ]
    assert len(skips) == 1


async def test_a_missing_next_track_is_logged_once_until_the_queue_changes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repeated resolves of a clip with nothing after it report the skip only once."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _attach_post(renderer, None)

    with caplog.at_level(logging.INFO, logger="tests.ai_radio.rendering"):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    skips = [r for r in caplog.records if "no next track in the queue" in r.getMessage()]
    assert len(skips) == 1


def _leader(*, gapless: bool) -> PlayerProtocol:
    """Return the protocol of a player queue that leads a group."""
    return playback_protocol(
        PlaybackMethod.PLAYER_QUEUE, gapless=gapless, player_id="player_b", name="Player B"
    )


@pytest.mark.parametrize(
    ("protocol", "posts"),
    [
        (playback_protocol(PlaybackMethod.CONTINUOUS, gapless=False), True),
        (playback_protocol(PlaybackMethod.PLAYER_QUEUE, gapless=True), True),
        (playback_protocol(PlaybackMethod.PLAYER_QUEUE, gapless=False), False),
        (playback_protocol(PlaybackMethod.TRACK_BY_TRACK, gapless=True), False),
        (playback_protocol(PlaybackMethod.TRACK_BY_TRACK, gapless=False), False),
        (sync_group(_leader(gapless=True)), True),
        (sync_group(_leader(gapless=False)), False),
        (sync_group(None), True),
    ],
    ids=[
        "continuous stream before its flow stream started",
        "queued on a gapless player",
        "queued on a player without gapless",
        "track by track on a gapless player",
        "track by track",
        "group led by a gapless player queue",
        "group led by a player queue without gapless",
        "group without a leader yet",
    ],
)
async def test_a_post_follows_the_playback_method_of_the_player(
    protocol: PlayerProtocol, posts: bool
) -> None:
    """A break carries over the next track where the playback method mixes one into the next."""
    renderer = DummyRenderer()
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _attach_post(renderer, _track_item(), analysis_onset=6.0, flow_mode=False, protocol=protocol)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    expected = TailOverlap(duration=5.6, next_queue_item_id="qi_track") if posts else None
    assert streamdetails.tail_overlap == expected


@pytest.mark.parametrize(
    ("next_item", "analysis_onset", "lyrics", "clip_seconds"),
    [
        # no next track
        (None, None, (None, None), 9),
        # no vocal onset anywhere
        (_track_item(), None, ("plain words", None), 9),
        # the vocal enters too early for the intro to carry anything
        (_track_item(), 1.5, (None, None), 9),
        # the break is too short to keep a head and still carry over
        (_track_item(), 6.0, (None, None), 2),
    ],
)
async def test_a_post_is_skipped_when_it_cannot_carry_over(
    next_item: QueueItem | None,
    analysis_onset: float | None,
    lyrics: tuple[str | None, str | None],
    clip_seconds: int,
) -> None:
    """A clip that cannot carry over the next track declares no overlap."""
    renderer = DummyRenderer()
    cast("Any", renderer)._probe_duration = AsyncMock(return_value=clip_seconds)
    clip = _posting_clip_item()
    _attach_queue(renderer, [clip])
    _attach_post(renderer, next_item, analysis_onset=analysis_onset, lyrics=lyrics)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is None


async def test_a_clip_from_a_section_without_posts_never_declares_one() -> None:
    """Only sections that opted in look at the next track at all."""
    renderer = DummyRenderer()
    clip = _clip_item("sess_001")
    _attach_queue(renderer, [clip])
    get_vocal_onset, _ = _attach_post(renderer, _track_item(), analysis_onset=6.0)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.tail_overlap is None
    get_vocal_onset.assert_not_awaited()


async def test_a_posting_clip_is_served_whole() -> None:
    """The declaration leaves the clip's own length and stream untouched."""
    plain = DummyRenderer()
    plain.measured_loudness = -17.0
    _attach_queue(plain, [_clip_item("sess_001")])
    posting = DummyRenderer()
    posting.measured_loudness = -17.0
    _attach_queue(posting, [_posting_clip_item()])
    _attach_post(posting, _track_item(), analysis_onset=6.0)

    without = await plain.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    with_post = await posting.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert with_post.tail_overlap is not None
    assert with_post.duration == without.duration == 9
    assert with_post.stream_type == without.stream_type == StreamType.CUSTOM
    assert with_post.path == without.path


def _song(index: int, duration: int | None = 200, available: bool = True) -> QueueItem:
    """Build a queue item for a record of the given length."""
    item = _track_item(f"qi_song_{index}")
    item.duration = duration
    item.available = available
    return item


def _play_queue(
    renderer: DummyRenderer,
    *,
    current_index: int = 0,
    state: PlaybackState = PlaybackState.PLAYING,
    elapsed: float = 0,
) -> dict[str, asyncio.Task[Any]]:
    """
    Put the attached queue in the given playback state and return the tasks it starts, by id.

    Tasks start eagerly, as they do on mass, so a render in flight already holds its lock.
    """
    mass = cast("Any", renderer).mass
    mass.player_queues.get = lambda queue_id: SimpleNamespace(
        queue_id=queue_id,
        state=state,
        current_index=current_index,
        corrected_elapsed_time=elapsed,
        flow_mode=True,
    )
    started: dict[str, asyncio.Task[Any]] = {}

    def create_task(target: Any, task_id: str) -> asyncio.Task[Any]:
        started[task_id] = asyncio.Task(target, loop=asyncio.get_running_loop(), eager_start=True)
        return started[task_id]

    mass.create_task = create_task
    return started


async def test_the_clips_of_the_next_two_items_render_ahead() -> None:
    """A playing queue renders the DJ clips one and two items ahead, and none further out."""
    renderer = DummyRenderer()
    clips = [_dj_clip_item("djlive", index) for index in range(1, 4)]
    _attach_queue(renderer, [_song(0), *clips])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())

    assert list(started) == ["ai_radio_render_ahead_djlive_001", "ai_radio_render_ahead_djlive_002"]
    assert [ATTR_RENDERED_TEXT in clip.extra_attributes for clip in clips] == [True, True, False]
    assert len(renderer.tts_texts) == 2


@pytest.mark.parametrize("state", [PlaybackState.PAUSED, PlaybackState.IDLE])
async def test_a_queue_that_is_not_playing_renders_nothing_ahead(state: PlaybackState) -> None:
    """A paused or idle queue may never reach its next clip, so nothing renders ahead."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_song(0), _dj_clip_item("djlive", 1)])
    started = _play_queue(renderer, state=state)

    renderer._render_ahead("player_a")

    assert started == {}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({ATTR_RENDERED_TEXT: "Already said."}, id="already rendered"),
        pytest.param({ATTR_QUEUE_DJ: False}, id="not a dj clip"),
        pytest.param({ATTR_PROMPT: ""}, id="no prompt"),
    ],
)
async def test_a_clip_with_nothing_to_render_is_not_rendered_ahead(
    overrides: dict[str, Any],
) -> None:
    """Only a pending DJ clip renders ahead, so an expired script is never generated twice."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    clip.extra_attributes.update(overrides)
    _attach_queue(renderer, [_song(0), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")

    assert started == {}


async def test_an_unplayable_clip_is_not_rendered_ahead() -> None:
    """A clip that already failed is skipped by the queue, so it does not render ahead."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    clip.available = False
    _attach_queue(renderer, [_song(0), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")

    assert started == {}


async def test_a_clip_that_is_rendering_is_not_rendered_ahead_again() -> None:
    """A clip whose render is in flight, ahead or requested by the queue, starts no second one."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_song(0), _dj_clip_item("djlive", 1)])
    started = _play_queue(renderer)

    async with renderer._lock_for("djlive_001"):
        renderer._render_ahead("player_a")
    assert started == {}

    renderer._render_ahead("player_a")
    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())

    assert renderer.llm_calls == 1


async def test_cancelling_the_renders_ahead_stops_one_in_flight() -> None:
    """A render started ahead stops before it reaches the engines once it is cancelled."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), clip])
    started = _play_queue(renderer)
    cancelled: list[str] = []

    def cancel_task(task_id: str) -> None:
        cancelled.append(task_id)
        started[task_id].cancel()

    cast("Any", renderer).mass.cancel_task = cancel_task
    renderer._render_ahead("player_a")

    renderer._cancel_renders_ahead()

    assert cancelled == ["ai_radio_render_ahead_djlive_001"]
    with pytest.raises(asyncio.CancelledError):
        await started["ai_radio_render_ahead_djlive_001"]
    assert renderer.llm_calls == 0
    assert ATTR_RENDERED_TEXT not in clip.extra_attributes


async def test_a_clip_rendered_ahead_reuses_its_script_and_plans_its_post_when_due() -> None:
    """The queue's own request airs the script rendered ahead, and only it plans the post."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1, **{ATTR_ALLOW_POST: True})
    _attach_queue(renderer, [_song(0), clip, _track_item()])
    _attach_post(renderer, _track_item(), analysis_onset=6.0)
    started = _play_queue(renderer)
    load_next_queue_item = cast("Any", renderer).mass.player_queues.load_next_queue_item

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())
    load_next_queue_item.assert_not_awaited()

    streamdetails = await renderer.get_stream_details("djlive_001", MediaType.SOUND_EFFECT)

    assert renderer.llm_calls == 1
    assert streamdetails.tail_overlap == TailOverlap(duration=5.6, next_queue_item_id="qi_track")
    load_next_queue_item.assert_awaited_once()


async def test_a_clip_that_fails_to_render_ahead_is_left_unplayable() -> None:
    """A failed render ahead counts against the DJ and marks the clip, without raising."""
    renderer, state = _failing_dj_renderer(0)
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())

    assert clip.available is False
    assert state.render_health.failures == 1


async def test_a_weather_required_clip_without_weather_is_left_unplayable() -> None:
    """A clip skipped for missing weather is marked, so a later event does not fetch it again."""
    renderer = NoWeatherRenderer()
    clip = _dj_clip_item("djlive", 1, **{ATTR_WEATHER_REQUIRED: True})
    _attach_queue(renderer, [_song(0), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())
    renderer._render_ahead("player_a")

    assert clip.available is False
    assert renderer.weather_calls == 1


@pytest.mark.parametrize(
    ("current_index", "elapsed"),
    [
        pytest.param(1, 0, id="clip is current"),
        pytest.param(0, 250, id="current record ran over its length"),
    ],
)
def test_a_clip_with_nothing_left_to_wait_for_airs_now(current_index: int, elapsed: float) -> None:
    """A clip that is due, or next behind a record that already ran out, airs right away."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), clip])
    _play_queue(renderer, current_index=current_index, elapsed=elapsed)

    assert renderer._seconds_until_airtime(clip) == 0


def test_a_clip_on_a_queue_that_plays_nothing_airs_now() -> None:
    """Without a current item there is nothing to wait for."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), clip])

    assert renderer._seconds_until_airtime(clip) == 0


@pytest.mark.parametrize("state", [PlaybackState.PAUSED, PlaybackState.IDLE])
def test_a_clip_started_on_a_queue_that_is_not_playing_airs_now(state: PlaybackState) -> None:
    """A stopped queue renders a clip to start with it, so the songs before it never play."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), _song(1), clip])
    _play_queue(renderer, state=state, elapsed=50)

    assert renderer._seconds_until_airtime(clip) == 0


@pytest.mark.parametrize(
    ("between", "expected"),
    [
        pytest.param(_song(1, duration=180), 150 + 180, id="record in between"),
        pytest.param(_song(1, duration=None), 150 + FALLBACK_TRACK_SECONDS, id="unknown length"),
        pytest.param(_song(1, available=False), 150, id="unplayable record is skipped"),
    ],
)
def test_a_clip_airs_once_the_current_record_and_the_ones_before_it_played(
    between: QueueItem, expected: float
) -> None:
    """The wait is the current record's remainder plus every playable record in between."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), between, clip])
    _play_queue(renderer, elapsed=50)

    assert renderer._seconds_until_airtime(clip) == expected


def test_an_unplayable_current_record_takes_no_airtime() -> None:
    """A record the queue is about to skip adds nothing to the wait."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0, available=False), _song(1, duration=180), clip])
    _play_queue(renderer)

    assert renderer._seconds_until_airtime(clip) == 180


def test_a_clip_behind_an_airing_clip_waits_for_its_loaded_length() -> None:
    """An airing clip counts with the length its stream details know, not a song's length."""
    renderer = DummyRenderer()
    airing = _dj_clip_item("djlive", 1)
    airing.streamdetails = cast("Any", SimpleNamespace(duration=20))
    clip = _dj_clip_item("djlive", 2)
    _attach_queue(renderer, [airing, _song(1, duration=180), clip])
    _play_queue(renderer, elapsed=5)

    assert renderer._seconds_until_airtime(clip) == 15 + 180


def test_a_clip_beyond_the_render_ahead_window_airs_now() -> None:
    """Only a jump to the clip renders it that far ahead, so it airs right away."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0), _song(1), _song(2), clip])
    _play_queue(renderer, elapsed=50)

    assert renderer._seconds_until_airtime(clip) == 0


async def test_the_timestamp_names_the_time_the_clip_airs() -> None:
    """A clip rendered ahead tells the time it airs, not the time it was rendered."""
    renderer = DummyRenderer()
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0, duration=1800), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())

    # the clock stands at 18:30 and the current record has half an hour left
    assert "19:00" in renderer.llm_prompts[0]


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        pytest.param(datetime(2026, 10, 25, 2, 59, tzinfo=AMSTERDAM), "02:02 CET", id="fall back"),
        pytest.param(datetime(2026, 3, 29, 1, 59, tzinfo=AMSTERDAM), "03:02 CEST", id="spring on"),
    ],
)
async def test_the_timestamp_counts_real_seconds_across_a_clock_change(
    now: datetime, expected: str
) -> None:
    """A wait across a daylight saving change names the time the clock shows when it airs."""
    renderer = DummyRenderer()
    cast("Any", renderer)._configured_now = lambda: now
    clip = _dj_clip_item("djlive", 1)
    _attach_queue(renderer, [_song(0, duration=180), clip])
    started = _play_queue(renderer)

    renderer._render_ahead("player_a")
    await asyncio.gather(*started.values())

    assert expected in renderer.llm_prompts[0]


class CopyingRenderer(DummyRenderer):
    """Harness that runs the mixin's real local copy against a stand-in ffmpeg."""

    _keep_local_copy = AIRadioRenderMixin._keep_local_copy


def _fake_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    audio_bytes: int,
    returncode: int = 0,
    report: bytes = b"",
    error: Exception | None = None,
) -> list[tuple[str, ...]]:
    """Stand in for the ffmpeg run that copies a clip, writing the given amount of audio."""
    calls: list[tuple[str, ...]] = []

    async def fake_check_output(*args: str, **_kwargs: Any) -> tuple[int, bytes]:
        calls.append(args)
        if error is not None:
            raise error
        Path(args[-1]).write_bytes(b"\0" * audio_bytes)
        return returncode, report

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.check_output", fake_check_output
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return calls


async def test_a_tts_link_is_copied_once_and_played_locally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The clip is read from the link a single time and airs from the local copy."""
    calls = _fake_ffmpeg(monkeypatch, tmp_path, audio_bytes=MIN_CLIP_COPY_BYTES * 10)
    renderer = CopyingRenderer()

    path = await renderer._keep_local_copy("http://ha.invalid/api/tts_proxy/1.mp3")

    assert Path(path).parent == tmp_path
    assert Path(path).name.startswith(CLIP_COPY_PREFIX)
    assert calls[0][calls[0].index("-i") + 1] == "http://ha.invalid/api/tts_proxy/1.mp3"
    assert calls[0][calls[0].index("-ar") + 1] == "48000"


async def test_a_transfer_that_errors_after_the_audio_keeps_the_clip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error closing the transfer after the last byte no longer throws the break away."""
    _fake_ffmpeg(
        monkeypatch,
        tmp_path,
        audio_bytes=MIN_CLIP_COPY_BYTES * 10,
        returncode=1,
        report=b"[in#0/mp3] Error during demuxing: Input/output error",
    )

    path = await CopyingRenderer()._keep_local_copy("http://ha.invalid/api/tts_proxy/1.mp3")

    assert Path(path).is_file()


async def test_a_transfer_without_audio_fails_and_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No speech arrived, so the clip fails, with the engine pointed at on a server error."""
    _fake_ffmpeg(
        monkeypatch,
        tmp_path,
        audio_bytes=44,
        returncode=1,
        report=b"http://ha.invalid/x: Server returned 5XX Server Error reply",
    )

    with pytest.raises(MusicAssistantError, match="The TTS engine failed"):
        await CopyingRenderer()._keep_local_copy("http://ha.invalid/api/tts_proxy/1.mp3")

    assert list(tmp_path.glob(f"{CLIP_COPY_PREFIX}*")) == []


async def test_a_stalled_transfer_fails_and_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fetch that times out fails the clip instead of hanging it."""
    _fake_ffmpeg(monkeypatch, tmp_path, audio_bytes=0, error=TimeoutError())

    with pytest.raises(MusicAssistantError, match="could not be fetched"):
        await CopyingRenderer()._keep_local_copy("http://ha.invalid/api/tts_proxy/1.mp3")

    assert list(tmp_path.glob(f"{CLIP_COPY_PREFIX}*")) == []


async def test_copies_left_from_an_earlier_run_are_cleaned_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A copy older than its lifetime is deleted the next time a clip is copied."""
    _fake_ffmpeg(monkeypatch, tmp_path, audio_bytes=MIN_CLIP_COPY_BYTES * 10)
    stale = tmp_path / f"{CLIP_COPY_PREFIX}old.wav"
    stale.write_bytes(b"old")
    old = time.time() - CLIP_COPY_LIFETIME - 10
    os.utime(stale, (old, old))
    unrelated = tmp_path / "someone_elses.wav"
    unrelated.write_bytes(b"keep")
    os.utime(unrelated, (old, old))

    await CopyingRenderer()._keep_local_copy("http://ha.invalid/api/tts_proxy/1.mp3")

    assert not stale.exists()
    assert unrelated.exists()


async def test_a_rendered_break_is_shown_to_the_hosts_next_break() -> None:
    """What a host aired reaches its next prompt, so it can avoid repeating itself."""
    renderer = DummyRenderer()
    first = _clip_item("sess_001", **{ATTR_HOST_ID: "mika"})
    second = _clip_item("sess_002", **{ATTR_HOST_ID: "mika"})
    _attach_queue(renderer, [first, second])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert BREAK_MEMORY_BREAKS_INSTRUCTION not in renderer.llm_prompts[0]
    assert BREAK_MEMORY_BREAKS_INSTRUCTION in renderer.llm_prompts[1]
    assert "(Weather): Good evening, it is warm out." in renderer.llm_prompts[1]
    assert BREAK_MEMORY_NEWS_INSTRUCTION not in renderer.llm_prompts[1]
    assert renderer.memory_writes == 2


async def test_break_memory_is_kept_per_host() -> None:
    """A host never sees the breaks another host aired."""
    renderer = DummyRenderer()
    _attach_queue(
        renderer,
        [
            _clip_item("sess_001", **{ATTR_HOST_ID: "mika"}),
            _clip_item("sess_002", **{ATTR_HOST_ID: "night_owl"}),
        ],
    )

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert BREAK_MEMORY_BREAKS_INSTRUCTION not in renderer.llm_prompts[1]


async def test_a_news_break_sees_the_news_already_reported() -> None:
    """A forced web search marks the news, and only the next news break is handed it."""
    renderer = DummyRenderer()
    news = {ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force"}
    _attach_queue(
        renderer,
        [
            _clip_item("sess_001", **news),
            _clip_item("sess_002", **news),
            _clip_item("sess_003", **{ATTR_HOST_ID: "mika"}),
        ],
    )

    for clip_id in ("sess_001", "sess_002", "sess_003"):
        await renderer.get_stream_details(clip_id, MediaType.SOUND_EFFECT)

    assert BREAK_MEMORY_NEWS_INSTRUCTION in renderer.llm_prompts[1]
    # the news is not a break to vary on, and a plain break has no use for the news
    assert BREAK_MEMORY_BREAKS_INSTRUCTION not in renderer.llm_prompts[1]
    assert BREAK_MEMORY_NEWS_INSTRUCTION not in renderer.llm_prompts[2]
    assert [entry["news"] for entry in renderer._break_memory["mika"]] == [True, True, False]


async def test_placed_memory_placeholders_are_filled_in_place() -> None:
    """A prompt that places the memory itself gets exactly that, and nothing is appended."""
    renderer = DummyRenderer()
    placed = _clip_item(
        "sess_002",
        **{ATTR_HOST_ID: "mika", ATTR_PROMPT: "Said: <recent_breaks> | News: <recent_news>"},
    )
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "mika"}), placed])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    prompt = renderer.llm_prompts[1]
    assert prompt.startswith("Said: - ")
    assert "Good evening, it is warm out." in prompt
    assert prompt.endswith(f"| News: {BREAK_MEMORY_EMPTY}")
    assert BREAK_MEMORY_BREAKS_INSTRUCTION not in prompt
    # asking for the news it already told makes the break a news break
    assert renderer._break_memory["mika"][-1]["news"] is True


async def test_disabled_break_memory_still_fills_placed_placeholders() -> None:
    """Turning the memory off stops the automatic reminder, not a placeholder placed on purpose."""
    renderer = DummyRenderer()
    renderer.break_memory_enabled = False
    _attach_queue(
        renderer,
        [
            _clip_item("sess_001", **{ATTR_HOST_ID: "mika"}),
            _clip_item("sess_002", **{ATTR_HOST_ID: "mika"}),
            _clip_item("sess_003", **{ATTR_HOST_ID: "mika", ATTR_PROMPT: "<recent_breaks>"}),
        ],
    )

    for clip_id in ("sess_001", "sess_002", "sess_003"):
        await renderer.get_stream_details(clip_id, MediaType.SOUND_EFFECT)

    assert BREAK_MEMORY_BREAKS_INSTRUCTION not in renderer.llm_prompts[1]
    assert "Good evening, it is warm out." in renderer.llm_prompts[2]


async def test_a_clip_without_a_host_is_not_remembered() -> None:
    """Memory is kept per host, so a clip nobody speaks leaves none behind."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_clip_item("sess_001")])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.memory_writes == 0
    assert not getattr(renderer, "_break_memory", {})


async def test_a_failed_generation_is_not_remembered() -> None:
    """Only a script that airs becomes part of the memory."""
    renderer = DummyRenderer()
    renderer.fail_generation = True
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "mika"})])

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.memory_writes == 0


# a plain transition: no weather or news in it, so only the general jingles fit
TRANSITION = {ATTR_HOST_ID: "mika", ATTR_SLOT_WHEN: "between_songs", ATTR_PROMPT: "Talk."}


def _host_with_effects(renderer: DummyRenderer, **effects: Any) -> None:
    """Give the renderer a host 'mika' dressing its breaks with the given sounds."""
    renderer._hosts["mika"] = {"effects": normalize_effects(effects)}


def _stub_sound_tags(monkeypatch: pytest.MonkeyPatch, seconds: float = 2.4) -> list[str]:
    """Make every sound probe report the given length, and return the probed paths."""
    probed: list[str] = []

    async def fake_parse_tags(path: str, **_kwargs: Any) -> Any:
        probed.append(path)
        return SimpleNamespace(duration=seconds)

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.clip_effects.async_parse_tags", fake_parse_tags
    )
    return probed


async def test_a_news_break_opens_with_the_hosts_news_jingle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The news jingle is levelled to the voice, and core learns the longer duration."""
    probed = _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _host_with_effects(renderer, news_jingle="/media/news.mp3", show_jingle="/media/ident.mp3")
    _attach_queue(
        renderer,
        [_clip_item("sess_001", **{ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force"})],
    )
    _attach_normalization(renderer, target=-14, boost=3)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    effects = streamdetails.data.effects
    assert probed == ["/media/news.mp3"]
    assert effects.bed is None
    # the voice airs at -14 + 3, so the jingle measured at -20 is lifted by 9 dB
    assert effects.jingle.gain_db == pytest.approx(9.0)
    assert streamdetails.duration == 9 + 2


async def test_the_first_break_of_a_show_opens_with_the_ident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A show's intro carries the show jingle, and the bed plays under it too."""
    _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _host_with_effects(
        renderer, show_jingle="/media/ident.mp3", music_bed="/media/bed.mp3", music_bed_level=-20
    )
    _attach_queue(
        renderer,
        [_clip_item("sess_001", **{ATTR_HOST_ID: "mika", ATTR_SLOT_WHEN: "start_of_playlist"})],
    )
    _attach_normalization(renderer, target=-14, boost=3)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    effects = streamdetails.data.effects
    assert effects.jingle.path == "/media/ident.mp3"
    assert effects.bed.path == "/media/bed.mp3"
    assert effects.bed.gain_db == pytest.approx(-11.0)


async def test_a_sound_that_cannot_be_read_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing file costs the effect, never the break."""

    async def broken_parse_tags(path: str, **_kwargs: Any) -> Any:
        raise InvalidDataError(f"{path} not found")

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.clip_effects.async_parse_tags", broken_parse_tags
    )
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _host_with_effects(renderer, news_jingle="/media/missing.mp3")
    _attach_queue(
        renderer,
        [_clip_item("sess_001", **{ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force"})],
    )

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.data.effects is None
    assert streamdetails.duration == 9


async def test_effects_play_even_when_the_queue_does_not_normalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The voice stays untouched, and the sounds are levelled against its own reading."""
    _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _host_with_effects(renderer, music_bed="/media/bed.mp3", music_bed_level=-20)
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "mika"})])
    _attach_normalization(renderer, enabled=False)

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.stream_type == StreamType.CUSTOM
    assert streamdetails.data.gain_db is None
    assert streamdetails.data.effects.bed.gain_db == pytest.approx(-18.0)


async def test_the_dressed_clip_keeps_the_limiter_last(monkeypatch: pytest.MonkeyPatch) -> None:
    """Voice levelling comes first, the effects after it and the limiter at the very end."""
    _stub_sound_tags(monkeypatch)
    captured: dict[str, Any] = {}

    async def fake_ffmpeg_stream(**kwargs: Any) -> AsyncGenerator[bytes]:
        captured.update(kwargs)
        yield b"pcm"

    monkeypatch.setattr(
        "music_assistant.providers.ai_radio.rendering.get_ffmpeg_stream", fake_ffmpeg_stream
    )
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    _host_with_effects(renderer, music_bed="/media/bed.mp3")
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "mika"})])
    _attach_normalization(renderer, target=-14, boost=3)
    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    [chunk async for chunk in renderer.get_audio_stream(streamdetails)]

    params = captured["filter_params"]
    assert params[:2] == [TTS_SPEECHNORM_FILTER, "volume=7.0dB"]
    assert any(isinstance(item, ComplexFilter) for item in params)
    assert params[-1] == f"alimiter=limit={TTS_PEAK_CEILING_DB}dB:level=false:latency=true"


async def test_a_host_without_effects_probes_no_sounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bare breaks never pay for a sound lookup."""
    probed = _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    renderer._hosts["mika"] = {"effects": normalize_effects(None)}
    _attach_queue(renderer, [_clip_item("sess_001", **{ATTR_HOST_ID: "mika"})])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert probed == []
    assert streamdetails.data is None or streamdetails.data.effects is None


def _jingle_host(renderer: DummyRenderer, selection: str = "ai", chance: int = 100) -> None:
    """Give 'mika' a library of two general jingles and a news jingle."""
    renderer._hosts["mika"] = {
        "effects": normalize_effects(
            {
                "jingles": [
                    {"source": "/media/calm.mp3", "tags": ["calm"], "text": "Mika hier."},
                    {"source": "/media/indie.mp3", "tags": ["indie"], "text": "Indie!"},
                    {"source": "/media/news.mp3", "tags": ["news"], "text": "Neues."},
                ],
                "jingle_selection": selection,
                "jingle_chance": chance,
            }
        )
    }


async def test_the_llm_picks_the_jingle_and_the_line_is_not_spoken() -> None:
    """The script's first line names the jingle, and only the script is voiced and kept."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.llm_reply = "JINGLE: 2\nGood evening, it is warm out."
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert '1. [calm] "Mika hier."' in renderer.llm_prompts[0]
    assert "news.mp3" not in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE] == "/media/indie.mp3"
    assert renderer.tts_texts == ["Good evening, it is warm out."]
    assert renderer._break_memory["mika"][-1]["text"] == "Good evening, it is warm out."


async def test_an_unanswered_choice_falls_back_to_the_genre_of_the_next_song() -> None:
    """When the LLM names no jingle, one tagged for the next song's genre is taken."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.next_genres = {"Indie Rock"}
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert item.extra_attributes[ATTR_JINGLE] == "/media/indie.mp3"


async def test_random_selection_never_asks_the_llm() -> None:
    """Left to chance, the prompt carries no jingle options."""
    renderer = DummyRenderer()
    _jingle_host(renderer, selection="random")
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force"})
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "JINGLE" not in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE] == "/media/news.mp3"


async def test_a_transition_without_luck_opens_without_a_jingle() -> None:
    """At a 0% chance plain transitions stay bare, and nothing is offered to the LLM."""
    renderer = DummyRenderer()
    _jingle_host(renderer, chance=0)
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "JINGLE" not in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE] == ""


async def test_the_same_jingle_does_not_open_two_breaks_in_a_row() -> None:
    """The host moves on to another jingle when there is one to move on to."""
    renderer = DummyRenderer()
    _jingle_host(renderer, selection="random")
    items = [_clip_item(f"sess_00{n}", **TRANSITION) for n in range(1, 5)]
    _attach_queue(renderer, items)

    for n in range(1, 5):
        await renderer.get_stream_details(f"sess_00{n}", MediaType.SOUND_EFFECT)

    picked = [item.extra_attributes[ATTR_JINGLE] for item in items]
    assert all(first != second for first, second in itertools.pairwise(picked))


async def test_the_llm_closes_a_break_with_a_jingle_into_the_next_song() -> None:
    """With a song to follow, the LLM may name a closer; neither line is voiced."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 1\nAFTER: 2\nGood evening."
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "'AFTER: <number or none>'" in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE] == "/media/calm.mp3"
    assert item.extra_attributes[ATTR_JINGLE_AFTER] == "/media/indie.mp3"
    assert renderer.tts_texts == ["Good evening."]


async def test_closing_jingles_keep_the_hosts_gap() -> None:
    """Once a break closed with a jingle, the next ones are not even offered one."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 1\nAFTER: 2\nGood evening."
    items = [_clip_item(f"sess_00{n}", **TRANSITION) for n in (1, 2)]
    _attach_queue(renderer, items)

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert "AFTER" not in renderer.llm_prompts[1]
    assert items[1].extra_attributes[ATTR_JINGLE_AFTER] == ""


async def test_a_declined_closer_keeps_the_gap_open() -> None:
    """'none' closes nothing, so the next break may still be offered one."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 1\nAFTER: none\nGood evening."
    items = [_clip_item(f"sess_00{n}", **TRANSITION) for n in (1, 2)]
    _attach_queue(renderer, items)

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_002", MediaType.SOUND_EFFECT)

    assert items[0].extra_attributes[ATTR_JINGLE_AFTER] == ""
    assert "AFTER" in renderer.llm_prompts[1]


async def test_no_closing_jingle_without_a_song_to_lead_into() -> None:
    """The last break of a show is not offered a closer."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "AFTER" not in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE_AFTER] == ""


async def test_a_section_decides_its_jingles_itself() -> None:
    """'always' opens a transition despite a 0% chance, 'never' keeps the closer away."""
    renderer = DummyRenderer()
    _jingle_host(renderer, chance=0)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 2\nGood evening."
    item = _clip_item(
        "sess_001",
        **TRANSITION,
        **{ATTR_JINGLE_BEFORE_MODE: "always", ATTR_JINGLE_AFTER_MODE: "never"},
    )
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "AFTER" not in renderer.llm_prompts[0]
    assert item.extra_attributes[ATTR_JINGLE] == "/media/indie.mp3"
    assert item.extra_attributes[ATTR_JINGLE_AFTER] == ""


@pytest.mark.parametrize(("post_fits", "closer"), [(False, "/media/indie.mp3"), (True, "")])
async def test_a_section_can_close_with_a_jingle_only_when_it_cannot_post(
    post_fits: bool, closer: str
) -> None:
    """'no_post' closes every break with a jingle, unless the voice can talk over the intro."""
    renderer = DummyRenderer()
    _jingle_host(renderer, chance=0)
    renderer.next_genres = set()
    renderer.llm_reply = "AFTER: 2\nGood evening."
    cast("Any", renderer)._post_fits = lambda _item, _onset: post_fits
    item = _clip_item(
        "sess_001",
        **TRANSITION,
        **{ATTR_JINGLE_BEFORE_MODE: "never", ATTR_JINGLE_AFTER_MODE: "no_post"},
    )
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert ("AFTER" in renderer.llm_prompts[0]) is not post_fits
    assert item.extra_attributes[ATTR_JINGLE_AFTER] == closer


@pytest.mark.parametrize(
    ("mode", "talks_over", "opener"),
    [
        pytest.param("no_post", False, "/media/indie.mp3", id="no talk-over, so a jingle"),
        pytest.param("no_post", True, "", id="the talk-over opens it"),
        pytest.param("always", True, "/media/indie.mp3", id="asked for every time"),
    ],
)
async def test_a_break_over_the_song_before_opens_without_a_jingle(
    mode: str, talks_over: bool, opener: str
) -> None:
    """A break that starts over an outro needs no opener, unless its section insists."""
    renderer = DummyRenderer()
    _jingle_host(renderer, chance=0)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 2\nGood evening."
    cast("Any", renderer)._talks_over = lambda _item: talks_over
    item = _clip_item(
        "sess_001",
        **TRANSITION,
        **{ATTR_JINGLE_BEFORE_MODE: mode, ATTR_JINGLE_AFTER_MODE: "never"},
    )
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert item.extra_attributes[ATTR_JINGLE] == opener


@pytest.mark.parametrize(
    ("talk_over", "delay"),
    [
        pytest.param(3.0, 3.0, id="the whole talk-over"),
        pytest.param(20.0, 6.0, id="at most half the break"),
    ],
)
async def test_the_bed_waits_for_the_song_under_the_voice(
    monkeypatch: pytest.MonkeyPatch, talk_over: float, delay: float
) -> None:
    """Under a break over an outro the bed only comes in once that song is over."""
    _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    _host_with_effects(renderer, music_bed="/media/bed.mp3")
    cast("Any", renderer)._talk_over_seconds = lambda _item: talk_over
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert streamdetails.data.effects.bed_delay == pytest.approx(delay, abs=1.0)


async def test_a_news_section_can_go_without_its_jingle() -> None:
    """'never' leaves even the news bare."""
    renderer = DummyRenderer()
    _jingle_host(renderer, selection="random")
    item = _clip_item(
        "sess_001",
        **{ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force", ATTR_JINGLE_BEFORE_MODE: "never"},
    )
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert item.extra_attributes[ATTR_JINGLE] == ""


async def test_without_the_llm_the_news_closes_with_another_jingle() -> None:
    """Left to chance, the news closes with a jingle other than the one it opened with."""
    renderer = DummyRenderer()
    _jingle_host(renderer, selection="random")
    renderer.next_genres = set()
    item = _clip_item("sess_001", **{ATTR_HOST_ID: "mika", ATTR_WEB_SEARCH_MODE: "force"})
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert item.extra_attributes[ATTR_JINGLE] == "/media/news.mp3"
    assert item.extra_attributes[ATTR_JINGLE_AFTER] in {"/media/calm.mp3", "/media/indie.mp3"}


async def test_a_plain_transition_left_to_chance_closes_bare() -> None:
    """Without the LLM and without a reason, a transition goes straight into the song."""
    renderer = DummyRenderer()
    _jingle_host(renderer, selection="random")
    renderer.next_genres = set()
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert item.extra_attributes[ATTR_JINGLE_AFTER] == ""


async def test_the_closing_jingle_is_mixed_in_after_the_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The picked closer is levelled like the opener and lengthens the announced break."""
    _stub_sound_tags(monkeypatch, seconds=3.0)
    renderer = DummyRenderer()
    _host_with_effects(renderer, jingles=[{"source": "/media/closer.mp3", "tags": []}])
    item = _clip_item(
        "sess_001",
        **{
            ATTR_HOST_ID: "mika",
            ATTR_JINGLE_BEFORE_MODE: "never",
            ATTR_JINGLE_AFTER_MODE: "always",
        },
    )
    _attach_queue(renderer, [item])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    effects = streamdetails.data.effects
    assert item.extra_attributes[ATTR_JINGLE_AFTER] == "/media/closer.mp3"
    assert effects.after.path == "/media/closer.mp3"
    assert streamdetails.duration == 9 + 3


async def test_the_host_does_not_read_out_the_jingles_words() -> None:
    """The LLM is told not to repeat a jingle, and an echo it writes anyway is cut."""
    renderer = DummyRenderer()
    renderer._hosts["mika"] = {
        "effects": normalize_effects(
            {
                "jingles": [
                    {"source": "/media/a.mp3", "tags": [], "text": "Kopf aus, Lautsprecher an"}
                ],
                "jingle_chance": 100,
            }
        )
    }
    renderer.llm_reply = "JINGLE: 1\nKopf aus, Lautsprecher an! Guten Abend."
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert "never say, quote or paraphrase" in renderer.llm_prompts[0]
    assert renderer.tts_texts == ["Guten Abend."]


@pytest.mark.parametrize("chance", [100, 0])
async def test_the_host_does_not_read_out_any_jingle_of_the_station(chance: int) -> None:
    """Words of a jingle that does not play are cut too, whether one plays or none does."""
    renderer = DummyRenderer()
    renderer._hosts["mika"] = {
        "effects": normalize_effects(
            {
                "jingles": [
                    {"source": "/media/a.mp3", "tags": [], "text": "Kopf aus, Lautsprecher an"},
                    {"source": "/media/b.mp3", "tags": [], "text": "Staub auf der Nadel"},
                ],
                "jingle_chance": chance,
            }
        )
    }
    # with no jingle on offer the LLM is not asked to pick one, so it writes no choice line
    choice_line = "JINGLE: 1\n" if chance else ""
    renderer.llm_reply = f"{choice_line}Guten Abend. Staub auf der Nadel, Gold im Ohr."
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    assert renderer.tts_texts == ["Guten Abend. Gold im Ohr."]


@pytest.mark.parametrize("jingle", [True, False])
async def test_a_break_over_the_intro_keeps_its_jingle_but_not_its_bed(
    monkeypatch: pytest.MonkeyPatch, jingle: bool
) -> None:
    """The next track's intro takes the place of the bed, and the post counts without it."""
    _stub_sound_tags(monkeypatch)
    renderer = DummyRenderer()
    renderer.measured_loudness = -18.0
    jingles = [{"source": "/media/ident.mp3", "tags": []}] if jingle else []
    _host_with_effects(renderer, jingles=jingles, jingle_chance=100, music_bed="/media/bed.mp3")
    post = AsyncMock(return_value=TailOverlap(duration=4.0, next_queue_item_id="next"))
    cast("Any", renderer)._plan_post = post
    attributes: dict[str, Any] = {**TRANSITION, ATTR_ALLOW_POST: True}
    item = _clip_item("sess_001", **attributes)
    _attach_queue(renderer, [item])

    streamdetails = await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    # 9 seconds of voice, and 2 of the jingle ahead of it
    seconds = 11 if jingle else 9
    assert post.await_args is not None
    assert post.await_args.args[2] == seconds
    assert streamdetails.duration == seconds
    effects = streamdetails.data.effects
    assert (effects.jingle.path if effects else None) == ("/media/ident.mp3" if jingle else None)
    assert effects is None or effects.bed is None


async def test_a_closing_jingle_keeps_the_voice_off_the_intro() -> None:
    """A break that closes with a jingle does not carry over the next track."""
    renderer = DummyRenderer()
    attributes: dict[str, Any] = {ATTR_ALLOW_POST: True, ATTR_JINGLE_AFTER: "/media/a.mp3"}
    item = _clip_item("sess_001", **attributes)

    assert await renderer._plan_post(item, "sess_001", 9) is None


async def test_the_genre_of_a_queued_song_comes_from_the_library() -> None:
    """The queue holds upcoming songs without metadata, so the library names their genre."""
    renderer = DummyRenderer()
    item = _clip_item("sess_001", **TRANSITION)
    _attach_queue(renderer, [item])
    track = Track(item_id="1", provider="library", name="Song", provider_mappings=set())
    renderer.mass.player_queues.get_next_item = lambda *_args: SimpleNamespace(media_item=track)
    stored = SimpleNamespace(metadata=SimpleNamespace(genres={"Indie Rock"}))
    renderer.mass.music = SimpleNamespace(
        tracks=SimpleNamespace(get_library_item_by_prov_id=AsyncMock(return_value=stored))
    )

    assert await renderer._next_track_genres(item) == {"indie rock"}


async def test_a_break_is_logged_with_its_script_and_its_jingles() -> None:
    """The log shows what was said, what played and how the break went into the next song."""
    renderer = DummyRenderer()
    _jingle_host(renderer)
    renderer.next_genres = set()
    renderer.llm_reply = "JINGLE: 1\nAFTER: 2\nGood evening."
    item = _clip_item("sess_001", **TRANSITION, **{ATTR_JINGLE_AFTER_MODE: "always"})
    _attach_queue(renderer, [item])

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)
    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    [entry] = await renderer.get_break_log()
    assert entry["queue_item_id"] == "qi_sess_001"
    assert entry["section"] == "Weather"
    assert entry["station_id"] == "st"
    assert entry["text"] == "Good evening."
    assert entry["jingle_before"] == item.extra_attributes[ATTR_JINGLE] != ""
    assert entry["jingle_after"] == item.extra_attributes[ATTR_JINGLE_AFTER] != ""
    assert entry["from_song"] == {"kind": "cut"}
    assert entry["into_song"] == {"kind": "jingle"}
    assert entry["skipped"] is None


@pytest.mark.parametrize(
    ("onset", "expected"),
    [
        pytest.param(6.0, {"kind": "post", "seconds": 5.6}, id="posts"),
        pytest.param(
            0.5, {"kind": "direct", "reason": {"code": "early_vocal", "seconds": 0.5}}, id="no room"
        ),
        pytest.param(None, {"kind": "direct", "reason": {"code": "no_lyrics"}}, id="no lyrics"),
    ],
)
async def test_the_log_tells_whether_the_break_posted(
    onset: float | None, expected: dict[str, Any]
) -> None:
    """A post is logged with its overlap, one that did not happen with its reason."""
    renderer = DummyRenderer()
    _attach_queue(renderer, [_posting_clip_item()])
    _attach_post(renderer, _track_item(), analysis_onset=onset)

    await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    [entry] = await renderer.get_break_log()
    assert entry["into_song"] == expected


@pytest.mark.parametrize(
    ("failure", "code"), [("fail_generation", "generation_failed"), ("fail_tts", "tts_failed")]
)
async def test_the_log_tells_why_a_break_was_left_out(failure: str, code: str) -> None:
    """A break whose script or voice failed is logged with what failed, not with the error."""
    renderer = DummyRenderer()
    setattr(renderer, failure, True)
    _attach_queue(renderer, [_clip_item("sess_001")])

    with pytest.raises(MediaNotFoundError):
        await renderer.get_stream_details("sess_001", MediaType.SOUND_EFFECT)

    [entry] = await renderer.get_break_log()
    assert entry["skipped"] == {"code": code}
