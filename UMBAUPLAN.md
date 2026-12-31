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

## Gespeicherte Daten (nur am Code geprüft, echte Dateien noch nicht)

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
nachher (die 21 neuen aus `test_plugin_lead_in.py`). Die Ausfälle kommen fast alle vom FFmpeg 7.1 auf
diesem Rechner, Music Assistant verlangt 8. Was diese Tests prüfen (vor allem echte Tonausgabe), ist
damit nicht belegt und muss mit FFmpeg 8 nachgeholt werden. `tests/providers/ai_radio`: 791 bestanden.

Oberfläche: halb fertig, als WIP lokal gespeichert, Grundlage ist Version 2.17.423. Alle Konflikte
sind aufgelöst, aber noch nichts ist geprüft (keine Pakete installiert, kein Typ-Check, keine Tests).
Nächster Schritt: Pakete installieren, Typ-Check und Tests, `ShowCard.test.ts` vom alten Befehl
`ai_radio/start` auf `ai_radio/stations/wish` plus normales Abspielen umstellen.

Danach: die gespeicherten Daten prüfen, sobald `ma-token.txt` da ist.

Für die Oberfläche: Das Protokoll kennt neue Gründe, die Texte brauchen:
`player_does_not_mix`, `load_timeout`, `load_failed`, `next_not_a_track` und bei ausgelassenen
Moderationen `paused`. `staging_failed`, `queue_changed` und `staged_gone` gibt es nicht mehr, und
`skipped` enthält nur noch `code`, keinen Fehlertext mehr.

Tests: Im Testaufbau fehlen ffmpeg 8 und einige Pakete anderer Anbieter. Deshalb scheitern schon auf
dem unveränderten Zweig Tests der Tonausgabe. Verglichen wird darum immer gegen den Commit davor.

## Annahmen, von Emily noch änderbar

1. Hörerwunsch: Startknopf mit Wunschfeld in der eigenen Oberfläche, gilt einmal für diese Sendung.
2. Laufende Sendung: vorerst die normalen Wiedergabetasten, keine eigene Anzeige mit Stopp.
3. Für den Test wird noch eine Kopie der drei Dateien gebraucht (nur lesen), der Zugang fehlt.
