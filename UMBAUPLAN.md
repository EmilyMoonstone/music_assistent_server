# Umbauplan: AI-Radio-Funktionen auf das neue Music Assistant

Stand: 30.12.2026
Neuer Branch: `feature/mika-radio-2027`, abgezweigt von upstream/dev `2c02338c7`.
Quelle: 30 eigene Commits auf `test/mika-radio` (`ca5782c28`). Dieser Branch und
`security/meteorjson-2026-12-30` bleiben unverändert.

## Was sich im neuen Music Assistant geändert hat

- Eine Sendung ist jetzt ein normaler Radiosender in der Bibliothek. Sie startet, indem man ihn
  abspielt. Die Befehle `ai_radio/start`, `stop` und `status` gibt es nicht mehr.
- Die Moderation hängt an der Warteschlange ("Queue-DJ") und plant ihre Pausen laufend neu.
- Sprechen übers Intro kann Music Assistant selbst (`TailOverlap`), dazu erkennt es den
  Gesangsbeginn auch per Audioanalyse statt nur aus Songtexten.

## Die 30 Commits

| Commit | Funktion | Upstream | Umgang |
|---|---|---|---|
| fd4196722 | Stimme über den nächsten Song mischen (Kern) | ja, eigenes Verfahren | entfällt, Upstream nutzen |
| b376cd3a4 | Abschnitt "darf übers Intro sprechen" | ja, gleicher Schalter `allow_post` | entfällt, Upstream nutzen |
| e5259d4ed | Korrekturen dazu | ja | entfällt |
| 9faa13dda | Gedächtnis der Moderation | nein | übernehmen |
| 4036e0360 | Jingles und Musikbett | nein | übernehmen, an neues Rendern anpassen |
| 5a4f9a195 | Jingle-Bibliothek mit Schlagworten, KI wählt | nein | übernehmen |
| 4e24d4809 | KI-Reihenfolge, Hörerwunsch | nein | Reihenfolge neu anbinden (`on_queue_start`); Wunsch: Frage 1 |
| 07596b76f | Jingles aus dem Medienordner wählen | nein | übernehmen |
| f25613c1f | Jingle auf Lautsprecher vorhören | nein | übernehmen |
| 441c5500c | Sprachclip lokal zwischenspeichern | nein | übernehmen |
| 519ef7d8c | Übergang vom Song davor (Kern) | nein | neu bauen |
| 5ad908a66 | Moderation wählt diesen Übergang | nein | übernehmen, nach dem Kern |
| 4e18b93a1 | Feineinstellung: Abstand, Höchstlänge, Absenkung | teilweise | auf das Upstream-Verfahren aufsetzen |
| 6f37bc7e5 | Spracherkennung über Home Assistant | nein | übernehmen |
| 69d476db2 | Jingle-Text per Spracherkennung | nein | übernehmen |
| c7b462e8c | Abschnitte wählen Jingles davor/danach | nein | übernehmen |
| 54aa63c79 | Dateien an KI-Anfragen | nein | übernehmen |
| c0e759c69 | KI hört Jingle an und schlägt Schlagworte vor | nein | übernehmen |
| c9c5969ee | Neutrale Dateinamen für KI-Anhänge | nein | mit 54aa63c79 zusammen |
| 31eb1204c, 3da812a4e | Jingle-Texte nicht vorlesen | nein | mit den Jingles |
| 4fffc17d1 | Vorhör-Link ohne Dateinamen | nein | mit dem Vorhören |
| 4b59a2807, 4bf8cc403 | Post vor Schluss-Jingle | nein | mit den Abschnitts-Jingles |
| abd1fe4d1 | Song davor absenken statt ausblenden | nein | mit dem Übergang |
| 45fa52e1a, c2f534318 | Jingle nur, wenn nicht über den Song gesprochen wird | nein | mit den Abschnitts-Jingles |
| 332f51a57 | Sprechen übers Outro | nein | neu bauen, nach dem Übergang |
| 668be16e8 | Pausen-Protokoll; Überblendung nicht in den Gesang | nein | neu anbinden (Warteschlange statt Sendungslauf) |
| ca5782c28 | Abschnitt probehören | nein | übernehmen |

Keine Funktion muss technisch wegfallen.

## Reihenfolge

1. Grundlagen: Spracherkennung, Dateien an KI-Anfragen
2. Sprachclip lokal zwischenspeichern
3. Gedächtnis der Moderation
4. Gespeicherte Felder und KI-Reihenfolge
5. Jingles: Bibliothek, Musikbett, Abschnitte, Vorhören, Analyse
6. Feineinstellung fürs Sprechen übers Intro
7. Übergang vom Song davor, Sprechen übers Outro (greift in die Tonmischung ein)
8. Pausen-Protokoll, Probehören
9. Eigene Oberfläche (32 eigene Commits, 13 Dateien mit Konflikten im Probelauf)
10. Test mit einer Kopie der echten Daten, dann Probe hören

## Gespeicherte Daten

- Dateinamen und Formatversionen sind in beiden Fassungen gleich (`stations.json` v3, `hosts.json`
  v1, `sections.json` v1). Eine eigene Umwandlung ist nach dem Code nicht nötig.
- Upstream allein verwirft beim Speichern unbekannte Felder (Jingles, Musikbett, KI-Reihenfolge,
  Sprechen übers Outro). Deshalb darf kein halb fertiger Stand mit den echten Daten laufen.
- Upstream wandelt "höchstens n-mal pro Stunde" beim ersten Start in einen Mindestabstand um
  (2-mal pro Stunde wird zu 30 Minuten Abstand) und schreibt die Datei neu. Der Rückweg zur alten
  App braucht darum eine Sicherung.

## Stand

Zweig `feature/mika-radio-2027` in beiden Ordnern (`server`, `frontend`).

Der Server-Teil ist umgezogen: Schritte 1 bis 7, das Sendeprotokoll (`ai_radio/breaks/log`) und das
Probehören (`ai_radio/hosts/probe`).

Vergleich der Tontests am 31.12.2026 (`werkzeug/vergleich2.sh 3260d8481`, vor und nach dem Eingriff in
die Tonmischung): vorher und nachher scheitern genau dieselben 426 Tests, 7140 bestehen vorher, 7161
nachher (die 21 neuen aus `test_plugin_lead_in.py`). Die Ausfälle kamen vom
FFmpeg 7.1 auf diesem Rechner und von fehlenden Paketen.

Wiederholt mit FFmpeg 8.1.4 aus `ffmpeg8/` (Herkunft und Prüfsumme in `ffmpeg8/HERKUNFT.txt`,
`werkzeug/ffmpeg8-tests.sh`): Von den 426 bleiben zwei Reste.
- `test_the_segments_of_a_dolby_digital_stream_play_as_the_item`: scheitert genauso auf dem
  unveränderten Original (2c02338c7). Die Länge des letzten Dolby-Stücks hängt von der FFmpeg-Fassung ab.
- `test_audio_analysis_live_sources.py`: lädt nicht, braucht `beat-this` und damit Torch.

`tests/providers/ai_radio`: 792 bestanden.

Oberfläche: umgezogen auf Version 2.17.423 und geprüft (31.12.2026). Alle 884 Testdateien bestehen
(12661 Tests), Lint der geänderten Dateien und Build laufen durch. Die Typ-Prüfung deckt nur die Teile
des KI-Radios und alles ab, was sie einbinden, ohne den Router (`werkzeug/tsc-teil.sh`). Für die ganze
App reichen 1,5 GB nicht, sie muss noch auf einem Rechner mit mehr Speicher laufen.

Skripte, alle mit Speicherprüfung: `werkzeug/vergleich2.sh`, `werkzeug/ui-tests.sh`,
`werkzeug/tsc-teil.sh`.

Probelauf am 31.12.2026 (`probelauf/start.sh`): der Server mit der neuen Oberfläche, erfundenen Songs,
einem nachgemachten KI- und Sprachdienst und zwei Schein-Playern, in einem Netzbereich ohne Verbindung
nach außen. Zwei Sendungen liefen durch, der Tonstrom wurde aufgenommen und ausgewertet: Begrüßung,
Jingles, Überblenden, Sprechen über Outro und Intro, KI-Reihenfolge, Hörerwunsch, Probehören, Protokoll
und Neustart funktionieren. Gefunden und behoben: Das Protokoll einer Sendung blieb leer, weil ihre
Pausen keine Sendungskennung trugen.

Test mit einer Kopie der echten Daten am 31.12.2026 (nur gelesen, `probelauf/uebernahme.py`):
- 5 Sender, 5 Moderationen und 30 Abschnitte kommen vollständig an, auch nach einmal Speichern. Texte,
  Stimmen, Jingles, Reihenfolge und Wahrscheinlichkeiten sind gleich.
- Geändert wird nur `hosts.json`: "höchstens 1-mal pro Stunde" wird an drei Stellen zu 60 Minuten Abstand.
  Regeln mit 0 (keine Grenze) fallen weg.
- Je Sender lief eine ganze Sendung auf Schein-Playern, mit nachgemachter KI, Stimme und Wetter und
  Ersatzdateien für Musik und Jingles: keine stille Sekunde, Mindestabstände bei Mika nachgezählt.
- Die Befehle `ai_radio/start`, `ai_radio/stop` und `ai_radio/status` gibt es nicht mehr. Ein Sender startet
  über `ai_radio://radio/<Sender>` und endet mit den normalen Wiedergabetasten.
- Nicht geprüft: echte Player, KI, Stimmen, Jingle-Dateien und Wiedergabelisten, dazu die übrigen Daten von
  Music Assistant (Bibliothek, Benutzer, Player-Einstellungen).

## Umschalten und zurück

Grundlage ist der Code beider Fassungen (alt `ca5782c28`, neu dieser Zweig). Mit echten Daten geprüft
sind nur Sender, Moderationen und Abschnitte, in der echten App ist noch nichts ausprobiert.

### Was der erste Start umschreibt

Alles liegt im Datenordner der App (`/data`).

| Datei | Was passiert | Kopie, die Music Assistant selbst anlegt |
|---|---|---|
| `library.db` | Aufbau 61 → 77. Scheitert das, beginnt der Server mit einer leeren Bibliothek und liest alles neu ein. | `library.db.backup` |
| `auth.db` (Benutzer, Zugänge) | Aufbau 5 → 7 | keine |
| `settings.json` | Player-Einstellungen werden aufgeteilt, weitere Umwandlungen folgen. SMB- und NFS-Quellen werden zu lokalen Quellen. | `settings.json.pre-player-split` (Stand davor), `settings.json.backup` (nur der vorletzte Stand) |
| `ai_radio/<Instanz>/hosts.json` | "höchstens n-mal pro Stunde" wird zum Mindestabstand | keine |
| `audio_analysis.db` | neu, übernimmt Analysedaten aus `library.db` | entfällt |

`stations.json`, `sections.json`, `queue_dj.json` und `break_memory.json` behalten ihr Format, werden im
Betrieb aber weiter beschrieben. Die eigenen Kopien reichen für den Rückweg nicht: Für `auth.db` und
`hosts.json` gibt es keine, und `library.db.backup` fehlt in jeder Home-Assistant-Sicherung.

### Vor dem Umschalten

1. Paket der Oberfläche veröffentlicht und im Server-Zweig eingetragen: erledigt (nächster Abschnitt).
2. Test mit einer Kopie der Sender, Moderationen und Abschnitte: bestanden.
3. Bisherige Werte notieren: `server_repo`, `frontend_repo`, `provider_repo`, `safe_mode` und die
   Version der App. Sie sind hier nicht bekannt.
4. Laufende Sendungen beenden und die App stoppen.
5. In Home Assistant eine Teilsicherung nur dieser App anlegen (Einstellungen → System → Sicherungen) und
   herunterladen. Sie enthält den Datenordner ohne `cache.db`, `collage_images`, `.cache` und
   `library.db.backup`. `library.db` selbst ist dabei.
6. Prüfen, dass die Sicherung fertig ist und die App enthält. Erst dann weiter.

### Umschalten

1. `server_repo` auf `EmilyMoonstone/music_assistent_server@feature/mika-radio-2027` setzen,
   `frontend_repo` leeren, speichern.
2. App starten und das Protokoll offen lassen. Der erste Start dauert länger. Nicht abbrechen.
3. Bei `Database migration failed` sofort stoppen und den Rückweg gehen.
4. Prüfen: Anmeldung, Bibliothek, Player und Gruppen, Musikquellen, Sender, Moderationen, Abschnitte und
   Jingles. Danach eine kurze Sendung auf einem Player.

### Zurück auf den alten Stand

1. App stoppen.
2. Die Teilsicherung dieser App wiederherstellen. Nicht nur die Optionen zurückstellen.
3. Vor dem Start `server_repo`, `frontend_repo` und die Version der App mit den Notizen vergleichen und
   bei Bedarf zurücksetzen. Startet die App nach dem Wiederherstellen von selbst, sofort stoppen und
   vergleichen.
4. App starten und Bibliothek, Player und Sender prüfen.

Alles, was nach dem Umschalten geändert wurde, geht dabei verloren.

**Die alte Fassung nie mit den umgeschriebenen Daten starten.** Sie bricht nicht ab: Sie trägt in
`library.db` und `auth.db` ihre alte Versionsnummer ein, obwohl der Aufbau neu ist, und überschreibt
`library.db.backup`. Ist das passiert, hilft nur die Teilsicherung.

## Weg der Oberfläche in die App

Die Entwickler-App baut die Oberfläche nur, wenn `frontend_repo` gesetzt ist. Bleibt es leer, nimmt sie
das fertige Paket, dessen Adresse und Prüfsumme in `requirements_all.txt` und `pyproject.toml` des
Servers stehen. Damit entfällt der Build in der Home-Assistant-VM:

1. Paket gebaut und auf Schlüssel, private Adressen und persönliche Daten geprüft: kein Fund.
2. Das Paket liegt im Fork der Oberfläche auf `feature/mika-radio-2027` im Ordner `release-pakete/`
   (Commit `e1155e4c`, 10 MB, Prüfsumme in `SHA256SUMS`). Emily hat die Veröffentlichung am 31.12.2026
   freigegeben. Ein GitHub-Release gibt es nicht, dafür fehlt auf dem Claude-Rechner der Zugang.
3. `requirements_all.txt` und `pyproject.toml` des Servers zeigen auf genau diesen Commit, mit Prüfsumme.
4. Offen: In der App `server_repo: EmilyMoonstone/music_assistent_server@feature/mika-radio-2027` eintragen
   und `frontend_repo` leer lassen. Erst nach "Vor dem Umschalten".

Geprüft am 31.12.2026: Der öffentliche Download hat die richtige Prüfsumme. In einer frischen Umgebung
ersetzt das Paket die Original-Oberfläche, der Server lässt sich von der öffentlichen Zweig-Adresse
installieren und startet. Er liefert alle 478 Dateien der Oberfläche genau so aus wie im Paket.
Weggelassen wurden aus Platzgründen Torch und die Pakete dazu (`beat-this`, `torchaudio`, `torchlibrosa`,
`rotary-embedding-torch`), außerdem `yappi`, weil hier ein C-Compiler fehlt.

Bei einem korrigierten Paket: Version hochzählen (`post2`), prüfen, in `release-pakete/` ablegen, hochladen,
dann Adresse und Prüfsumme in beiden Dateien des Servers ändern. Den Commit mit dem alten Paket nicht
entfernen, sonst lässt sich ein älterer Server-Stand nicht mehr installieren.

## Annahmen, von Emily noch änderbar

1. Hörerwunsch: Startknopf mit Wunschfeld in der eigenen Oberfläche, gilt einmal für diese Sendung.
2. Laufende Sendung: vorerst die normalen Wiedergabetasten, keine eigene Anzeige mit Stopp.
