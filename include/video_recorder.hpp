#pragma once
// Linux: turns RGBA frames into an MP4 file through an external ffmpeg. No shell is involved.

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

// Accepts "WIDTHxHEIGHT" with even numbers from 320 to 4096 (NVENC's H.264 limit).
inline bool parseVideoSize(const char* text, int& width, int& height) {
  int w = 0, h = 0, used = 0;
  if (!text || text[0] < '0' || text[0] > '9') return false;
  if (std::sscanf(text, "%5dx%n", &w, &used) != 1 || used == 0) return false;
  const char* second = text + used;
  if (second[0] < '0' || second[0] > '9') return false;
  used = 0;
  if (std::sscanf(second, "%5d%n", &h, &used) != 1 || second[used] != '\0') return false;
  auto valid = [](int v) { return v >= 320 && v <= 4096 && v % 2 == 0; };
  if (!valid(w) || !valid(h)) return false;
  width = w;
  height = h;
  return true;
}

// Use from one thread, in a process that ignores SIGPIPE.
class VideoRecorder {
 public:
  VideoRecorder() = default;
  VideoRecorder(const VideoRecorder&) = delete;
  VideoRecorder& operator=(const VideoRecorder&) = delete;
  ~VideoRecorder() {
    std::string ignored;
    if (isOpen()) finish(ignored);
  }

  bool isOpen() const { return pid_ > 0; }

  bool start(const std::string& path, int width, int height, std::string& error) {
    if (isOpen()) { error = "a recording is already running"; return false; }
    failed_ = false;
    frameBytes_ = static_cast<size_t>(width) * height * 4;
    const std::string size = std::to_string(width) + "x" + std::to_string(height);

    // A one-frame trial at the real size shows whether NVENC works before any frame is at stake.
    pid_t trial = spawn({"ffmpeg", "-nostdin", "-loglevel", "quiet", "-f", "lavfi", "-i", "color=size=" + size + ":rate=60",
                         "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"}, -1, true, error);
    if (trial < 0) return false;
    const bool nvenc = waitFor(trial) == 0;

    int fds[2];
    if (pipe2(fds, O_CLOEXEC) != 0) { error = std::string("cannot create a pipe: ") + std::strerror(errno); return false; }
    std::vector<std::string> args{"ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", size,
                                  "-r", "60", "-i", "-", "-vf", "vflip"};
    if (nvenc) {
      const double ratio = (static_cast<double>(width) * height) / (1560.0 * 920.0);
      const int mbit = static_cast<int>(std::lround(20.0 * std::pow(std::max(1.0, ratio), 0.75)));
      args.insert(args.end(), {"-c:v", "h264_nvenc", "-preset", "p4", "-b:v", std::to_string(mbit) + "M"});
    } else {
      args.insert(args.end(), {"-c:v", "libx264", "-preset", "fast", "-crf", "18"});
    }
    args.insert(args.end(), {"-pix_fmt", "yuv420p", "file:" + path}); // file: keeps odd names from being read as options or URLs
    pid_ = spawn(args, fds[0], false, error);
    close(fds[0]);
    if (pid_ < 0) { close(fds[1]); return false; }
    pipe_ = fds[1];
    return true;
  }

  // One frame: width x height x 4 bytes, bottom row first.
  bool writeFrame(const uint8_t* rgba) {
    if (!isOpen() || failed_) return false;
    for (size_t done = 0; done < frameBytes_;) {
      ssize_t n = write(pipe_, rgba + done, frameBytes_ - done);
      if (n > 0) done += static_cast<size_t>(n);
      else if (n < 0 && errno == EINTR) continue;
      else { failed_ = true; return false; }
    }
    return true;
  }

  bool finish(std::string& error) {
    if (!isOpen()) { error = "no recording is running"; return false; }
    close(pipe_);
    const int status = waitFor(pid_);
    pipe_ = -1;
    pid_ = -1;
    if (status == 0 && !failed_) return true;
    error = status != 0 ? "ffmpeg stopped with an error (code " + std::to_string(status) + ")" : "ffmpeg stopped before the end";
    return false;
  }

 private:
  // stdinFd < 0 leaves standard input alone. Returns the process id, or -1 with a reason.
  static pid_t spawn(const std::vector<std::string>& args, int stdinFd, bool quiet, std::string& error) {
    std::vector<char*> argv;
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attr;
    posix_spawn_file_actions_init(&actions);
    posix_spawnattr_init(&attr);
    if (stdinFd >= 0) posix_spawn_file_actions_adddup2(&actions, stdinFd, STDIN_FILENO);
    if (quiet) {
      posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
      posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    }
    sigset_t defaults;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    posix_spawnattr_setsigdefault(&attr, &defaults);
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGDEF);

    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, argv[0], &actions, &attr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    posix_spawnattr_destroy(&attr);
    if (rc == 0) return pid;
    error = rc == ENOENT ? "ffmpeg is not installed" : std::string("cannot start ffmpeg: ") + std::strerror(rc);
    return -1;
  }

  // Exit code of the process; 128 or more if a signal ended it.
  static int waitFor(pid_t pid) {
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
      if (errno != EINTR) return 255;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
  }

  pid_t pid_ = -1;
  int pipe_ = -1;
  size_t frameBytes_ = 0;
  bool failed_ = false;
};
