# GigaAM Transcriber v0.10.0

**On Linux, GigaAM now runs on the video card.** The Windows app gets two fixes. The notes of
v0.9 follow.

- **An installer for Ubuntu.** Download `GigaAmTranscriber-v0.10.0-ubuntu-x64.deb` and open it: FFmpeg and
  WebKitGTK are installed by themselves, and the app appears in the menu. For Ubuntu 24.04 and
  later; the `.tar.gz` stays for other systems.
- **About 4 times faster on Linux.** An 87-minute lecture takes 28.5 s on a laptop RTX 4070; five
  minutes of it take 1.9 s instead of 7.3 s on the laptop's Ryzen 7 7840HS. The text is the same, word for word.
- **No CUDA needed.** It uses Vulkan, which comes with the usual video card driver, through ONNX
  Runtime's WebGPU plugin. The unpacked app is about 33 MB larger.
- **Which cards:** **Авто** uses a separate video card. Only an NVIDIA RTX 4070 (laptop) was tested; other
  NVIDIA, AMD and Intel cards should work, please report if yours does not. On integrated graphics
  GigaAM was slower than on the processor, so **Авто** stays on the processor there.
- **If the card fails** or its memory is full (GigaAM takes up to about 5 GB), **Авто** goes on with
  the processor, also in the middle of a file.
- **Suggestions from Whisper start by themselves on Linux too** after a file read on the card,
  once Whisper is downloaded.
- **Fixed: weak video cards on Windows.** When the card stops responding, **Авто** now goes on with the
  processor. Before, the file failed, and in some cases a part of the text could be missing without a message.
- **Fixed: a stopped file no longer replaces a full transcript.** After **Отмена** the finished part is
  saved as `name-transcript-partial.txt`. Before, it overwrote the text of an earlier full run.
- **Fixed: the page jumped up in the settings.** On Linux a click on a device or on the marks of doubtful
  words could push the top of the window out of view and leave its lower half empty.
- Speakers are still found on the processor on Linux: the card was no faster there.

## New in v0.9.2

One fix after v0.9.1.

- **No more false "Windows заблокировал файлы программы" message at start.** When the app
  was unpacked from the downloaded zip with Explorer and started twice at once (for example a
  double-click done twice while the first start was still loading), one copy could show this
  message and quit, sometimes both, although nothing was blocked: the other copy had just
  unblocked the files. Now a file that is already unblocked counts as unblocked, a busy file is
  tried again, and the message appears only if Windows really refuses to load the program's
  files. Each such start is noted in `startup.log` in
  `%LOCALAPPDATA%\GigaAmTranscriber`.

## New in v0.9.1

Fixes and small changes after v0.9.0.

- **Dragging files no longer freezes the window.** With a long list of files, the window
  hung while files were dragged over it, and "Отпустите, чтобы добавить файлы" stayed on screen
  for a long time after the drop. The size of the dropped file did not matter. Each drag event
  made the window library copy the whole page into a 10 MB message (0.6-0.8 s per event); now
  it copies only the drop area (2 ms).
- **Subtitles without punctuation is easier to find.** The checkbox in **Настройки** now sits
  right under the two subtitle formats, in a single column of formats, and stays greyed out while
  neither subtitle file is saved automatically. The **Файлы** menu above the text has the same
  checkbox: ticking it there also rewrites the subtitle files already saved for that recording.
- **Whisper without a video card uses faster-whisper.** On a PC where whisper.cpp finds no
  Vulkan video card (or with **Процессор** chosen), choosing Whisper downloads its faster-whisper
  version (780 MB) instead of whisper.cpp's (547 MB): on the processor it reads about 1.4 times
  faster and searches suggestions 1.6-2 times faster. PCs with a video card keep whisper.cpp.
  Choosing whisper.cpp in **Настройки** -> **Whisper на процессоре** still downloads whisper.cpp.
- Clicking the chosen model again after "Не сейчас" asks to download it again.

## New in v0.9.0

GigaAM v4, the new version of the recognition model (salute-developers, released 2026-11-27,
MIT licence), is now the default. It writes English words and English speech in Latin letters
far better than v3, drops fillers such as "э-э" and "м-м", and is a little faster. The download
is smaller (about 600 MB instead of 960): only GigaAM v4 RNNT is inside the app, the other
GigaAM models download when chosen. Also new: subtitles without punctuation.

### GigaAM v4

- On four of our own recordings (a lecture with English terms, a call, an interview and a
  recording half in English) we listened to 160 places where v3 and v4 wrote different words:
  v4 was right in 88, v3 in 29, both in 28, neither in 15. In the recording half in English
  v4 won all 40: v3 wrote English as Russian-looking gibberish.
- Where v3 still wins: English abbreviations in a call full of network terms, which v4
  sometimes writes in Cyrillic ("типи" for TCP, "НДП" for NTP, "айпиви шесть" for IPv6). These
  words are underlined as doubtful, so the Whisper suggestion search reads them again and
  offers the Latin spelling. For such recordings GigaAM v3 RNNT can still be chosen.
- v4 has no language setting: it reads Russian and English as they come.
- Speed, 19-minute lecture on a laptop (RTX 4070, Ryzen 7 7840HS): 7.9 s on the video card
  (v3: 8.9 s) and 49 s on the processor (v3: 61 s). See BENCHMARK.md.
- The wavy and dotted underlines of doubtful words mean the same as before: v4's confidence is
  put on v3's scale, so the same settings underline about as many words (lecture 6.1 % of the
  words, v3 6.2 %).

### Models and downloads

- **Настройки** -> **Модель** offers GigaAM v4 RNNT (default, inside the app), GigaAM v4 CTC,
  GigaAM v3 RNNT, GigaAM v3 CTC and Whisper. The first time one that is not inside is chosen,
  the app asks to download it (425-466 MB each, from this repository's `models-2` release).
  **Распознать заново** on a selected part offers every model that is downloaded.
- The window names the models in full ("GigaAM v4 RNNT", "GigaAM v3 CTC"), also in the list
  line under each file.
- Settings saved by earlier versions that chose RNNT or CTC (GigaAM v3) now start with
  GigaAM v4 RNNT, because v3 is no longer inside the app; choose v3 again to download it.
  Transcripts saved earlier keep their model names.
- The downloadable GigaAM v3 models are a new export: on a video card they read every piece
  exactly as the processor does. The v3 files inside v0.8 and earlier let the padding of a
  batch on the video card change a few words in 1-10 % of the pieces.
- Command line: the model names are `v4-RNNT` (default), `v4-CTC`, `RNNT` and `CTC` (GigaAM v3),
  `Whisper`. A model that is not inside is downloaded first:
  `gigaam-cli --download RNNT`, then `gigaam-cli file.mp3 --model RNNT`.

### Subtitles without punctuation

- **Настройки** -> under **Сохранять рядом с файлом**: **В субтитрах без знаков препинания**
  leaves commas, full stops, question marks and quotes out of both subtitle files (**Субтитры**
  and **Бегущие субтитры**). Capitals, hyphens inside words and numbers such as 2,5 or 10:30
  stay; the other files keep their punctuation.
- Command line: `--subtitles-without-punctuation`.

## Windows

`GigaAmTranscriber-v0.9.1-windows-x64.zip` (about 600 MB): unzip it anywhere and
run `GigaAmTranscriber.exe`; `gigaam-cli.exe` beside it is the command line. GigaAM v4 RNNT
and FFmpeg are inside; GigaAM uses any DirectX 12 GPU through DirectML, Whisper any Vulkan GPU,
both with the CPU as fallback. The EXEs are not code-signed, so Windows SmartScreen may ask
once. Models downloaded by earlier versions (Whisper, the speaker models) are found
automatically.

## Linux

`GigaAmTranscriber-v0.9.1-linux-x64.tar.gz` (about 530 MB): the window and
`gigaam-cli`, GigaAM v4 RNNT inside. GigaAM and Whisper run on the CPU (the Linux app
also carries whisper.cpp's Vulkan backend, not yet tried on a Linux GPU). Unpack it and run
`./GigaAmTranscriber/GigaAmTranscriber`.

The system must have glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40 and
later), FFmpeg and, for the window, WebKitGTK 4.1:

    sudo apt install ffmpeg gir1.2-webkit2-4.1
    sudo dnf install ffmpeg-free webkit2gtk4.1 gobject-introspection   # Fedora

## Downloads

- `GigaAmTranscriber-v0.9.1-windows-x64.zip` - Windows app.
- `GigaAmTranscriber-v0.9.1-linux-x64.tar.gz` - Linux app.
- `THIRD_PARTY_LICENSES.zip` - licences of the bundled components, one folder per app
  (`windows/`, `linux/`; also inside the app folders).
- `FFmpeg-8.0.1-source.zip` - source of the FFmpeg build in the Windows app (GPLv3).
- `SHA256SUMS.txt` - checksums of the files above.

GigaAM v4 CTC and GigaAM v3 RNNT and CTC are assets of the separate `models-2` release; the
Whisper models and the speaker models are assets of `models-1` or come from Hugging Face. The
app downloads them when they are first needed and checks each file's size and SHA-256.

Notes of earlier versions: https://github.com/bigflyy/GigaAmTranscriber/releases
