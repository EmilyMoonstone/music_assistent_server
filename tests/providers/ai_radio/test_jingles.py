"""Tests for the commands that fill a host's jingle library."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from music_assistant_models.errors import (
    InsufficientPermissions,
    InvalidDataError,
    MusicAssistantError,
    ResourceTemporarilyUnavailable,
)

from music_assistant.providers.ai_radio import jingles as ai_radio_jingles
from music_assistant.providers.ai_radio.provider import AIRadioProvider


@pytest.fixture
def provider() -> AIRadioProvider:
    """Build a provider with just what the jingle commands need."""
    instance = AIRadioProvider.__new__(AIRadioProvider)
    instance.logger = logging.getLogger("test.ai_radio.jingles")
    instance._jingle_previews = {}
    return instance


async def test_inspecting_a_jingle_reads_its_words_from_the_lyrics(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The words a Suno jingle says come back without its cue marks."""

    async def fake_parse_tags(path: str, **_kwargs: Any) -> Any:
        assert path == "/media/ai_radio/floskeln.mp3"
        return SimpleNamespace(
            duration=9.29,
            title="Keine Floskeln",
            lyrics="[Spoken, dry] Keine Floskeln. Mika am Mikro. [End]",
        )

    monkeypatch.setattr(ai_radio_jingles, "async_parse_tags", fake_parse_tags)

    info = await provider.inspect_jingle(" /media/ai_radio/floskeln.mp3 ")

    assert info == {
        "duration": 9.29,
        "title": "Keine Floskeln",
        "text": "Keine Floskeln. Mika am Mikro.",
        "text_source": "tags",
    }
    with pytest.raises(InvalidDataError):
        await provider.inspect_jingle("floskeln.mp3")


def _untagged_jingle(
    provider: Any, monkeypatch: pytest.MonkeyPatch, heard: str | Exception
) -> list[Any]:
    """Let a jingle carry no lyrics tag and a speech engine hear the given words."""
    provider.mass = MagicMock()

    async def fake_parse_tags(_path: str, **_kwargs: Any) -> Any:
        return SimpleNamespace(duration=6.0, title="Station ID", lyrics=None)

    calls: list[Any] = []

    async def fake_transcribe(_mass: Any, source: str, language: str | None, **_kwargs: Any) -> str:
        calls.append((source, language))
        if isinstance(heard, Exception):
            raise heard
        return heard

    monkeypatch.setattr(ai_radio_jingles, "async_parse_tags", fake_parse_tags)
    monkeypatch.setattr(ai_radio_jingles, "transcribe", fake_transcribe)
    return calls


async def test_inspecting_a_jingle_without_lyrics_listens_for_its_words(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked to, a jingle without a lyrics tag is transcribed in the host's language."""
    calls = _untagged_jingle(provider, monkeypatch, "  Das Radio   für Musikentdecker \n mit Mika ")

    info = await provider.inspect_jingle(
        "/media/ai_radio/id.mp3", transcribe_speech=True, language="de_DE"
    )

    assert info["text"] == "Das Radio für Musikentdecker mit Mika"
    assert info["text_source"] == "speech"
    assert calls == [("/media/ai_radio/id.mp3", "de-DE")]


async def test_inspecting_a_jingle_only_listens_when_asked(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the request, and for the built-in gong, nothing is sent to an engine."""
    calls = _untagged_jingle(provider, monkeypatch, "unused")

    info = await provider.inspect_jingle("/media/ai_radio/id.mp3")
    gong = await provider.inspect_jingle("builtin", transcribe_speech=True)

    assert (info["text"], info["text_source"]) == ("", "")
    assert (gong["text"], gong["text_source"]) == ("", "")
    assert calls == []


async def test_inspecting_a_jingle_reports_a_failed_transcription(
    provider: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no engine could listen, the reason reaches the caller."""
    _untagged_jingle(
        provider, monkeypatch, MusicAssistantError("Every speech-to-text engine failed")
    )

    with pytest.raises(MusicAssistantError, match="Every speech-to-text engine failed"):
        await provider.inspect_jingle("/media/ai_radio/id.mp3", transcribe_speech=True)


@pytest.fixture
def media(provider: Any, tmp_path: Path) -> Path:
    """Point the jingle browser at a media folder holding a few jingles and other files."""
    root = tmp_path / "media"
    jingles = root / "ai_radio" / "jingles"
    jingles.mkdir(parents=True)
    for name in ("Neues aus dem Untergrund.mp3", "a calm one.M4A", "cover.jpg", ".hidden.mp3"):
        (jingles / name).write_bytes(b"")
    (root / "movies").mkdir()
    (tmp_path / "secret.mp3").write_bytes(b"")
    provider._jingle_media_root = str(root)
    return root


async def test_browsing_starts_at_the_media_folder(provider: Any, media: Path) -> None:
    """Without a path the media folder is listed, and it has no parent to go up to."""
    listing = await provider.browse_jingles()

    assert listing["path"] == str(media.resolve())
    assert listing["parent"] is None
    assert [folder["name"] for folder in listing["folders"]] == ["ai_radio", "movies"]
    assert listing["files"] == []


async def test_browsing_a_folder_lists_only_its_sound_files(provider: Any, media: Path) -> None:
    """Pictures and hidden files are left out, sounds are sorted by name."""
    folder = media / "ai_radio" / "jingles"

    listing = await provider.browse_jingles(str(folder))

    assert [item["name"] for item in listing["files"]] == [
        "a calm one.M4A",
        "Neues aus dem Untergrund.mp3",
    ]
    assert listing["files"][1]["path"] == str(folder.resolve() / "Neues aus dem Untergrund.mp3")
    assert listing["parent"] == str((media / "ai_radio").resolve())


async def test_browsing_never_leaves_the_media_folder(provider: Any, media: Path) -> None:
    """A path outside the media folder, or one climbing out of it, is refused."""
    with pytest.raises(InvalidDataError):
        await provider.browse_jingles(str(media / ".."))
    with pytest.raises(InvalidDataError):
        await provider.browse_jingles(str(media / "missing"))


def _preview_mass(provider: Any) -> AsyncMock:
    """Give the provider a stream server address and record the announcements it plays."""
    announce = AsyncMock()
    provider.mass = SimpleNamespace(
        streams=SimpleNamespace(base_url="http://ma.local:8097"),
        players=SimpleNamespace(play_announcement=announce),
    )
    provider._jingle_previews = {}
    return announce


def _preview_request(url: str) -> Any:
    """Build the request the announcement renderer sends for a preview link."""
    return SimpleNamespace(path=url.removeprefix("http://ma.local:8097"))


async def test_a_jingle_is_previewed_through_a_short_lived_link(provider: Any, media: Path) -> None:
    """The announcement gets a stream server link that serves exactly that file."""
    announce = _preview_mass(provider)
    jingle = media / "ai_radio" / "jingles" / "Neues aus dem Untergrund.mp3"

    await provider.preview_jingle(str(jingle), "kitchen")

    player_id, url = announce.call_args.args
    assert player_id == "kitchen"
    assert announce.call_args.kwargs == {"pre_announce": False}
    assert url.startswith("http://ma.local:8097/ai_radio/jingle_preview/")
    assert url.endswith(".mp3")
    response = await provider._serve_jingle_preview(_preview_request(url))
    assert Path(response._path) == jingle.resolve()


async def test_a_preview_link_never_carries_the_file_name(provider: Any, media: Path) -> None:
    """Umlauts and spaces stay out of the link, which still serves the file."""
    announce = _preview_mass(provider)
    jingle = media / "ai_radio" / "jingles" / "Für die Szene.MP3"
    jingle.write_bytes(b"jingle")

    await provider.preview_jingle(str(jingle), "kitchen")

    url = announce.call_args.args[1]
    assert url.isascii()
    assert "Szene" not in url
    assert url.endswith(".mp3")
    response = await provider._serve_jingle_preview(_preview_request(url))
    assert Path(response._path) == jingle.resolve()


async def test_an_expired_or_unknown_preview_link_serves_nothing(
    provider: Any, media: Path
) -> None:
    """A link stops working once its time is up, and a made-up one never works."""
    announce = _preview_mass(provider)
    await provider.preview_jingle(str(media / "ai_radio" / "jingles" / "a calm one.M4A"), "p1")
    url = announce.call_args.args[1]
    token = Path(url).stem
    provider._jingle_previews[token] = (provider._jingle_previews[token][0], 0.0)

    with pytest.raises(web.HTTPNotFound):
        await provider._serve_jingle_preview(_preview_request(url))
    with pytest.raises(web.HTTPNotFound):
        await provider._serve_jingle_preview(
            _preview_request("http://ma.local:8097/ai_radio/jingle_preview/guess.mp3")
        )


async def test_only_media_files_the_gong_and_urls_can_be_previewed(
    provider: Any, media: Path
) -> None:
    """Files outside the media folder or missing ones are refused, URLs play as they are."""
    announce = _preview_mass(provider)

    with pytest.raises(InvalidDataError):
        await provider.preview_jingle(str(media.parent / "secret.mp3"), "p1")
    with pytest.raises(InvalidDataError):
        await provider.preview_jingle(str(media / "missing.mp3"), "p1")
    assert announce.await_count == 0

    await provider.preview_jingle("https://example.test/jingle.mp3", "p1")
    assert announce.call_args.args == ("p1", "https://example.test/jingle.mp3")
    await provider.preview_jingle("builtin", "p1")
    assert announce.call_args.args[1].startswith("http://ma.local:8097/ai_radio/jingle_preview/")


async def test_a_jingle_is_not_previewed_on_a_player_without_access(
    provider: Any, media: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user who may not use the player cannot make it play a jingle."""
    announce = _preview_mass(provider)
    jingle = media / "ai_radio" / "jingles" / "a calm one.M4A"
    monkeypatch.setattr(
        ai_radio_jingles, "check_player_access", MagicMock(side_effect=InsufficientPermissions("p"))
    )

    with pytest.raises(InsufficientPermissions):
        await provider.preview_jingle(str(jingle), "p1")

    announce.assert_not_awaited()


def _listening_ai(provider: Any, reply: str | Exception) -> AsyncMock:
    """Give the provider an AI engine that answers with the given reply."""
    query = AsyncMock(side_effect=[reply])
    provider.mass = SimpleNamespace(
        ai=SimpleNamespace(query_text_engine=query), metadata=SimpleNamespace(locale="en_US")
    )
    provider._get_ai_engine = AsyncMock(return_value="engine")
    return query


async def test_analysing_a_jingle_lets_the_ai_listen_to_the_file(
    provider: Any, media: Path
) -> None:
    """The file goes along as an attachment and the answer comes back in library form."""
    query = _listening_ai(
        provider, '{"tags": ["intro", "Upbeat"], "text": "Mika!", "style": "Hell und laut."}'
    )
    jingle = media / "ai_radio" / "jingles" / "a calm one.M4A"

    analysis = await provider.analyze_jingle(f" {jingle} ", language="de_DE")

    assert analysis == {"tags": ["intro", "upbeat"], "text": "Mika!", "style": "Hell und laut."}
    call = query.await_args
    assert call is not None
    assert "'de-DE'" in call.args[0]
    assert call.kwargs["engine"] == "engine"
    assert [item.path for item in call.kwargs["attachments"]] == [str(jingle.resolve())]


async def test_only_files_in_the_media_folder_are_sent_to_the_ai(
    provider: Any, media: Path
) -> None:
    """The gong, a URL, a missing file and a file outside the media folder stay here."""
    query = _listening_ai(provider, "{}")

    for source in (
        "builtin",
        "https://example.test/jingle.mp3",
        str(media / "missing.mp3"),
        str(media.parent / "secret.mp3"),
        str(media / ".." / "secret.mp3"),
    ):
        with pytest.raises(InvalidDataError):
            await provider.analyze_jingle(source)

    query.assert_not_awaited()


async def test_a_failed_analysis_reaches_the_caller(provider: Any, media: Path) -> None:
    """When the engine fails, the caller hears about it instead of getting empty tags."""
    _listening_ai(provider, ResourceTemporarilyUnavailable("engine failed"))

    with pytest.raises(ResourceTemporarilyUnavailable):
        await provider.analyze_jingle(str(media / "ai_radio" / "jingles" / "a calm one.M4A"))
