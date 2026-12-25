# Recording video (Linux)

The Linux app can save what it draws as an MP4 file, up to 4096x4096, whatever the size of your screen. You need `ffmpeg` (`sudo apt install ffmpeg`). The macOS and Windows versions cannot record.

## Quick start

```bash
make
./bin/blackwell-cosmos --preset 2 --record ~/Videos/merger.mp4 --seconds 20 --size 3840x2160
```

This saves 20 seconds of the galaxy merger in 4K at 60 frames per second. The galaxies merge at about 14 seconds.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--record FILE` | Record to this MP4 file. An existing file is overwritten without asking. | off |
| `--seconds N` | Length of the video | 8 |
| `--size WxH` | Video size: even numbers from 320 to 4096. Leaves the on-screen controls out of the video. | 1560x920, with the controls |
| `--preset N` | World to open, 1 to 7 | 1 |
| `--particles N` | Number of particles, 16384 to 1048576 | 1048576 |

Worlds: 1 Gargantua Kerr black hole, 2 Milky Way x Andromeda merger, 3 TRAPPIST-1 protoplanetary disk, 4 Gargantua binary accretion, 5 Hyperion shepherd moon choir, 6 Orpheus counter-rotating galaxy, 7 Chenciner-Montgomery 3-star storm.

## What to expect

- **Time:** every frame is drawn and saved in turn, so recording can take longer than the video lasts. On an RTX 5070 Laptop GPU, 20 seconds of 4K took about one minute. The preview looks choppy; the video plays smoothly at 60 frames per second.
- **File size:** about 200 MB for 20 seconds of 4K.
- **Controls:** the mouse, buttons and keys work while recording, and the camera moves and effects you make appear in the video. Useful keys: `Space` pause, `R` restart the world, `A` camera spin, `G` grid, `B` glow, `Q` or `Esc` stop early and keep what was recorded.
- **Encoder:** NVIDIA's hardware encoder when it works, otherwise `x264` on the processor, which is slower.

## Sound

`--record` saves no sound, and the app is silent while recording. Its sound is played live, and would drift away from the picture whenever recording runs slower than real time. For a video with sound, run the app without `--record` and capture its window and the desktop audio with a screen recorder such as OBS Studio.

## If it fails

The app prints the reason and exits with code 1.

| Message | What to do |
|---|---|
| `ffmpeg is not installed` | Install it and try again |
| `--size needs WIDTHxHEIGHT ...` | Use even numbers from 320 to 4096, such as `3840x2160` |
| `--size works only together with --record` | Add `--record FILE` |
| `Recording failed: ffmpeg stopped with an error` | Read the line `ffmpeg` printed: usually the folder does not exist or the disk is full |
| `the GPU refused a ... image` | Choose a smaller size |

Design: [`design/video-recording.md`](design/video-recording.md).
