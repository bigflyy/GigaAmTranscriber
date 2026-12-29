# GigaAM Transcriber v0.11.0

**Share a recording with somebody else as one file,** and undo a mistake.

- **Share a recording.** **Экспорт** -> **Поделиться записью...** saves one `.transcript` file: the text with your
  corrections, the speaker names and, if you want, the sound. The other person drops it onto their GigaAM (0.11.0 or
  later) and reads and listens at once; nothing is recognised again. A 2-hour recording takes about 30 MB with sound,
  less than 1 MB without.
- **Rename a recording** in the list (**...** -> **Переименовать...**). The file on the disk keeps its name.
- **Undo and redo** changes to the text and the speakers with Ctrl+Z and Ctrl+Shift+Z, until the window is closed.
- **Listen to a speaker.** **Послушать голос** in a speaker's menu plays a short phrase where only they talk, so you know
  whom you are naming or merging.
- **A question before work is lost:** merging speakers, removing a recording and recognising it again now ask first.
- The **Файлы** button is now called **Экспорт**. The speakers' percentages always add up to 100.
- **Fixed: "Следующая реплика" stood still.** It now goes on to the speaker's next reply with each press.
- **Fixed on Linux:** the sound did not play while a VPN or proxy was on; files dropped onto the window were not added;
  the volume slider jumped back.
- **Fixed:** the pictures on the buttons were off centre on some computers.

## Windows

`GigaAmTranscriber-v0.11.0-windows-x64.zip` (about 625 MB): unzip it anywhere and
run `GigaAmTranscriber.exe`; `gigaam-cli.exe` beside it is the command line. GigaAM v4 RNNT
and FFmpeg are inside; GigaAM uses any DirectX 12 GPU through DirectML, Whisper any Vulkan GPU,
both with the CPU as fallback. The EXEs are not code-signed, so Windows SmartScreen may ask
once. Models downloaded by earlier versions (Whisper, the speaker models) are found
automatically.

## Linux

**Ubuntu 24.04 and later, Debian 13:** `GigaAmTranscriber-v0.11.0-ubuntu-x64.deb` (about 565 MB). Open it, or run

    sudo apt install ./GigaAmTranscriber-v0.11.0-ubuntu-x64.deb

**Other systems:** `GigaAmTranscriber-v0.11.0-linux-x64.tar.gz` (about 570 MB). Unpack it and run
`./GigaAmTranscriber/GigaAmTranscriber`. The system must have glibc 2.39 or newer (for example Fedora 40
and later), FFmpeg and, for the window, WebKitGTK 4.1:

    sudo apt install ffmpeg gir1.2-webkit2-4.1
    sudo dnf install ffmpeg-free webkit2gtk4.1 gobject-introspection   # Fedora

Both hold the window and `gigaam-cli`, with GigaAM v4 RNNT inside. GigaAM and Whisper use the video card
through Vulkan, with the processor as fallback.

## Downloads

- `GigaAmTranscriber-v0.11.0-windows-x64.zip` - Windows app.
- `GigaAmTranscriber-v0.11.0-ubuntu-x64.deb` - Linux app, installer for Ubuntu and Debian.
- `GigaAmTranscriber-v0.11.0-linux-x64.tar.gz` - Linux app for other systems.
- `THIRD_PARTY_LICENSES.zip` - licences of the bundled components, one folder per app
  (`windows/`, `linux/`; also inside the app folders).
- `FFmpeg-8.0.1-source.zip` - source of the FFmpeg build in the Windows app (GPLv3).
- `SHA256SUMS.txt` - checksums of the files above.

GigaAM v4 CTC and GigaAM v3 RNNT and CTC are assets of the separate `models-2` release; the
Whisper models and the speaker models are assets of `models-1` or come from Hugging Face. The
app downloads them when they are first needed and checks each file's size and SHA-256.

Older versions and their notes: https://github.com/bigflyy/GigaAmTranscriber/releases
