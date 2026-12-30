"""Filing jingles in a host's library: picking, hearing, reading and tagging them."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from aiohttp import web
from music_assistant_models.errors import InvalidDataError

from music_assistant.helpers.stt import transcribe
from music_assistant.helpers.tags import async_parse_tags
from music_assistant.models.plugin import AIAttachment

from .constants import (
    AI_QUERY_TIMEOUT_SECONDS,
    EFFECT_BUILTIN_JINGLE,
    JINGLE_FILE_EXTENSIONS,
    JINGLE_MEDIA_ROOT,
    JINGLE_PREVIEW_ROUTE,
    JINGLE_PREVIEW_SECONDS,
    LOUDNESS_MEASURE_TIMEOUT,
)
from .effects import (
    is_valid_source,
    jingle_analysis_prompt,
    jingle_text,
    jingle_text_from_lyrics,
    parse_jingle_analysis,
    resolve_source,
)
from .helpers import check_player_access

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant
    from music_assistant.models.plugin import AIEngine


class AIRadioJinglesMixin:
    """Mixin with the commands to fill a host's jingle library."""

    mass: MusicAssistant
    logger: logging.Logger
    # preview link token -> (jingle file, monotonic time the link expires)
    _jingle_previews: dict[str, tuple[Path, float]]
    # where jingles are browsed from, a class attribute so tests can point it elsewhere
    _jingle_media_root: str = JINGLE_MEDIA_ROOT

    if TYPE_CHECKING:

        async def _get_ai_engine(self) -> AIEngine: ...
        def _tts_language(self, host_language: str | None = None) -> str | None: ...

    async def inspect_jingle(
        self, source: str, transcribe_speech: bool = False, language: str | None = None
    ) -> dict[str, Any]:
        """
        Return what a jingle carries: how long it runs, its title and the words it says.

        The words come from the file's lyrics tag, which tools like Suno fill in. A file
        without them can be listened to by a speech-to-text engine instead.

        :param source: The built-in gong, or the file path or URL of the jingle.
        :param transcribe_speech: Listen for the words when the lyrics tag has none.
        :param language: The language the jingle speaks, the host's or else the server's.
        """
        source = source.strip()
        if source != EFFECT_BUILTIN_JINGLE and not is_valid_source(source):
            raise InvalidDataError("A jingle must be an absolute file path or an http(s) URL")
        async with asyncio.timeout(LOUDNESS_MEASURE_TIMEOUT):
            tags = await async_parse_tags(resolve_source(source), require_duration=True)
        text = jingle_text_from_lyrics(tags.lyrics)
        text_source = "tags" if text else ""
        # the gong says nothing, so it is never sent off to be listened to
        if not text and transcribe_speech and source != EFFECT_BUILTIN_JINGLE:
            heard = await transcribe(
                self.mass, source, self._tts_language(language), logger=self.logger
            )
            if text := jingle_text(heard):
                text_source = "speech"
        return {
            "duration": tags.duration,
            "title": tags.title or "",
            "text": text,
            "text_source": text_source,
        }

    async def analyze_jingle(self, source: str, language: str | None = None) -> dict[str, Any]:
        """
        Let the AI listen to a jingle and suggest how to file it: tags, its words and its style.

        :param source: The path of the jingle in the media folder.
        :param language: The locale the style note is written for, the host's or the server's.
        """
        source = source.strip()
        if not source.startswith("/"):
            raise InvalidDataError("Only a jingle file in the media folder can be analysed")
        # the file leaves the server, so nothing outside the media folder may go along
        _root, path = await self._resolve_in_media(Path(source))
        if not await asyncio.to_thread(path.is_file):
            raise InvalidDataError(f"Jingle not found: {source}")
        engine = await self._get_ai_engine()
        reply = await self.mass.ai.query_text_engine(
            jingle_analysis_prompt(self._tts_language(language) or self.mass.metadata.locale),
            timeout=AI_QUERY_TIMEOUT_SECONDS,
            engine=engine,
            attachments=[AIAttachment(path=str(path))],
        )
        self.logger.debug("AI Radio jingle %s analysed: %s", source, reply)
        return parse_jingle_analysis(reply)

    async def browse_jingles(self, path: str | None = None) -> dict[str, Any]:
        """
        List the folders and sound files of a folder in the media folder, to pick jingles from.

        :param path: The folder to list, the media folder itself when omitted.
        """
        target = Path(path or self._jingle_media_root)
        resolved_root, resolved = await self._resolve_in_media(target)
        try:
            folders, files = await asyncio.to_thread(_list_sound_folder, resolved)
        except (FileNotFoundError, NotADirectoryError) as err:
            raise InvalidDataError(f"Folder not found: {target}") from err
        return {
            "path": str(resolved),
            "parent": str(resolved.parent) if resolved != resolved_root else None,
            "folders": [{"name": item.name, "path": str(item)} for item in folders],
            "files": [{"name": item.name, "path": str(item)} for item in files],
        }

    async def preview_jingle(self, source: str, player_id: str) -> None:
        """
        Play a jingle on a player as an announcement, to hear it before tagging it.

        :param source: The built-in gong, a file in the media folder or a URL.
        :param player_id: The player to play it on.
        """
        check_player_access(player_id)
        source = source.strip()
        if source.startswith(("http://", "https://")):
            url = source
        else:
            if source == EFFECT_BUILTIN_JINGLE:
                path = Path(resolve_source(source))
            else:
                _root, path = await self._resolve_in_media(Path(source))
            if not await asyncio.to_thread(path.is_file):
                raise InvalidDataError(f"Jingle not found: {source}")
            url = self._jingle_preview_url(path)
        await self.mass.players.play_announcement(player_id, url, pre_announce=False)

    async def _resolve_in_media(self, target: Path) -> tuple[Path, Path]:
        """Return the resolved media folder and target, refusing a target outside of it."""
        root = Path(self._jingle_media_root)
        # resolved so a ".." or a symlink cannot lead out of the media folder
        resolved_root, resolved = await asyncio.gather(
            asyncio.to_thread(root.resolve), asyncio.to_thread(target.resolve)
        )
        if not resolved.is_relative_to(resolved_root):
            raise InvalidDataError(f"Jingles can only be picked from {root}")
        return resolved_root, resolved

    def _jingle_preview_url(self, path: Path) -> str:
        """Return a short-lived stream server link that serves one jingle file."""
        now = time.monotonic()
        # links are only asked for while someone edits a host, so pruning here is enough
        self._jingle_previews = {
            token: entry for token, entry in self._jingle_previews.items() if entry[1] > now
        }
        token = uuid4().hex
        self._jingle_previews[token] = (path, now + JINGLE_PREVIEW_SECONDS)
        # the link only carries the token and a known extension, never the file name, so a
        # name with umlauts or spaces cannot trip up the player fetching it
        suffix = path.suffix.lower() if path.suffix.lower() in JINGLE_FILE_EXTENSIONS else ""
        return f"{self.mass.streams.base_url}{JINGLE_PREVIEW_ROUTE}/{token}{suffix}"

    async def _serve_jingle_preview(self, request: web.Request) -> web.StreamResponse:
        """Serve the jingle a preview link was made for, while the link is still valid."""
        token = Path(request.path).stem
        entry = self._jingle_previews.get(token)
        if entry is None or entry[1] <= time.monotonic():
            raise web.HTTPNotFound(reason="Unknown or expired jingle preview")
        return web.FileResponse(entry[0])


def _list_sound_folder(folder: Path) -> tuple[list[Path], list[Path]]:
    """Return the visible subfolders and sound files of a folder, each sorted by name."""
    folders: list[Path] = []
    files: list[Path] = []
    for entry in folder.iterdir():
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            folders.append(entry)
        elif entry.suffix.lower() in JINGLE_FILE_EXTENSIONS:
            files.append(entry)
    return sorted(folders, key=lambda item: item.name.lower()), sorted(
        files, key=lambda item: item.name.lower()
    )
