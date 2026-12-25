// Linux: size parsing and recording through ffmpeg, including its failures. Run with: make test
#include "video_recorder.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;
static int failures = 0;
static void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

static std::string readCommand(const std::string& cmd) {
  std::string out;
  if (FILE* p = popen(cmd.c_str(), "r")) {
    char buf[256];
    while (size_t n = std::fread(buf, 1, sizeof buf, p)) out.append(buf, n);
    pclose(p);
  }
  return out;
}

int main() {
  std::signal(SIGPIPE, SIG_IGN); // As the app does
  int w = 7, h = 7;
  check(parseVideoSize("3840x2160", w, h) && w == 3840 && h == 2160, "size: 3840x2160");
  check(parseVideoSize("320x4096", w, h) && w == 320 && h == 4096, "size: limits 320 and 4096");
  bool refused = true;
  w = h = 7;
  for (const char* bad : {"", "3840", "3840x", "x2160", "3841x2160", "3840x2161", "0x0", "318x320", "4098x2160", "3840x2160p",
                          "-3840x2160", "3840x-2160", "3840 x2160", "3840x 2160", "999999x2160", "3840X2160", "4K"})
    refused = refused && !parseVideoSize(bad, w, h);
  check(refused && !parseVideoSize(nullptr, w, h) && w == 7 && h == 7, "size: 18 invalid texts refused, values untouched");

  std::string dir = (fs::temp_directory_path() / "blackwell-recorder-test-XXXXXX").string();
  if (!mkdtemp(dir.data())) return 1;
  const std::string path = std::getenv("PATH") ? std::getenv("PATH") : "/usr/bin:/bin";
  const bool haveFfmpeg = std::system("ffmpeg -version > /dev/null 2>&1 && ffprobe -version > /dev/null 2>&1") == 0;
  const int W = 320, H = 320;
  std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 4, 255);
  // First half of the buffer red, second half blue: rows run bottom to top, so blue belongs at the top of the video.
  for (size_t i = 0; i < frame.size(); i += 4) {
    const bool first = i < frame.size() / 2;
    frame[i] = first ? 255 : 0;
    frame[i + 1] = 0;
    frame[i + 2] = first ? 0 : 255;
  }
  std::string error;

  if (haveFfmpeg) {
    const std::string name = dir + "/it's a \"$(touch pwned)\" clip.mp4";
    VideoRecorder r;
    bool ok = r.start(name, W, H, error);
    for (int i = 0; i < 10; ++i) ok = ok && r.writeFrame(frame.data());
    ok = ok && r.finish(error);
    check(ok && fs::exists(name), "records to a name with quotes, spaces and $( )");
    if (fs::exists(name)) fs::rename(name, dir + "/clip.mp4");
    const std::string info = readCommand("ffprobe -v error -count_frames -select_streams v -show_entries "
                                         "stream=width,height,nb_read_frames -of csv=p=0 " + dir + "/clip.mp4");
    check(info == "320,320,10\n", "video is 320x320 with 10 frames");
    const std::string px = readCommand("ffmpeg -loglevel error -i " + dir + "/clip.mp4 -frames:v 1 -f rawvideo -pix_fmt rgb24 -");
    check(px.size() == static_cast<size_t>(W) * H * 3 && static_cast<uint8_t>(px[2]) > 180 && static_cast<uint8_t>(px[0]) < 80 &&
              static_cast<uint8_t>(px[px.size() - 3]) > 180, "video is the right way up");

    VideoRecorder bad;
    bool wrote = bad.start(dir + "/missing folder/x.mp4", W, H, error);
    for (int i = 0; wrote && i < 200; ++i) wrote = bad.writeFrame(frame.data());
    error.clear();
    check(!wrote && !bad.finish(error) && !error.empty(), "unwritable folder: reported as failed");
  } else {
    std::puts("skip  ffmpeg or ffprobe is not installed: real recordings not checked");
  }

  const std::string fakeDir = dir + "/fake";
  fs::create_directory(fakeDir);
  setenv("PATH", fakeDir.c_str(), 1);
  VideoRecorder none;
  error.clear();
  check(!none.start(dir + "/x.mp4", W, H, error) && error == "ffmpeg is not installed" && !none.isOpen(), "missing ffmpeg: reported at the start");

  std::ofstream(fakeDir + "/ffmpeg") << "#!/bin/sh\nhead -c 500000 > /dev/null\nexit 3\n";
  fs::permissions(fakeDir + "/ffmpeg", fs::perms::owner_all);
  setenv("PATH", (fakeDir + ":" + path).c_str(), 1);
  if (!freopen("/dev/null", "r", stdin)) return 1; // The trial run reads standard input in this fake
  VideoRecorder dying;
  bool wrote = dying.start(dir + "/x.mp4", W, H, error);
  int frames = 0;
  while (wrote && frames < 200) { wrote = dying.writeFrame(frame.data()); ++frames; }
  error.clear();
  check(!wrote && frames < 200 && !dying.writeFrame(frame.data()) && !dying.finish(error) &&
            error.find("code 3") != std::string::npos, "ffmpeg dies midway: writing stops and the code is reported");

  fs::remove_all(dir);
  std::printf(failures ? "%d recorder check(s) failed\n" : "All recorder checks passed\n", failures);
  return failures ? 1 : 0;
}
