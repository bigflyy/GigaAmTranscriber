# GigaAM Transcriber v0.10.0

**On Linux, GigaAM now runs on the video card.** The Windows app gets two fixes.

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

## Windows

`GigaAmTranscriber-v0.10.0-windows-x64.zip` (about 625 MB): unzip it anywhere and
run `GigaAmTranscriber.exe`; `gigaam-cli.exe` beside it is the command line. GigaAM v4 RNNT
and FFmpeg are inside; GigaAM uses any DirectX 12 GPU through DirectML, Whisper any Vulkan GPU,
both with the CPU as fallback. The EXEs are not code-signed, so Windows SmartScreen may ask
once. Models downloaded by earlier versions (Whisper, the speaker models) are found
automatically.

## Linux

**Ubuntu 24.04 and later, Debian 13:** `GigaAmTranscriber-v0.10.0-ubuntu-x64.deb` (about 565 MB). Open it, or run

    sudo apt install ./GigaAmTranscriber-v0.10.0-ubuntu-x64.deb

**Other systems:** `GigaAmTranscriber-v0.10.0-linux-x64.tar.gz` (about 570 MB). Unpack it and run
`./GigaAmTranscriber/GigaAmTranscriber`. The system must have glibc 2.39 or newer (for example Fedora 40
and later), FFmpeg and, for the window, WebKitGTK 4.1:

    sudo apt install ffmpeg gir1.2-webkit2-4.1
    sudo dnf install ffmpeg-free webkit2gtk4.1 gobject-introspection   # Fedora

Both hold the window and `gigaam-cli`, with GigaAM v4 RNNT inside. GigaAM and Whisper use the video card
through Vulkan, with the processor as fallback.

## Downloads

- `GigaAmTranscriber-v0.10.0-windows-x64.zip` - Windows app.
- `GigaAmTranscriber-v0.10.0-ubuntu-x64.deb` - Linux app, installer for Ubuntu and Debian.
- `GigaAmTranscriber-v0.10.0-linux-x64.tar.gz` - Linux app for other systems.
- `THIRD_PARTY_LICENSES.zip` - licences of the bundled components, one folder per app
  (`windows/`, `linux/`; also inside the app folders).
- `FFmpeg-8.0.1-source.zip` - source of the FFmpeg build in the Windows app (GPLv3).
- `SHA256SUMS.txt` - checksums of the files above.

GigaAM v4 CTC and GigaAM v3 RNNT and CTC are assets of the separate `models-2` release; the
Whisper models and the speaker models are assets of `models-1` or come from Hugging Face. The
app downloads them when they are first needed and checks each file's size and SHA-256.

Older versions and their notes: https://github.com/bigflyy/GigaAmTranscriber/releases
