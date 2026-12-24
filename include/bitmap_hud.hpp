#pragma once
// Crisp lightweight 5x7 ASCII pixel-font HUD renderer for native OpenGL 4.6 overlay

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

class BitmapHudBuffer {
 public:
  int width = 580;
  int height = 168;
  std::vector<uint8_t> rgba;

  BitmapHudBuffer(int w = 580, int h = 168) : width(w), height(h), rgba(w * h * 4, 0) {}

  void clearCard() {
    std::fill(rgba.begin(), rgba.end(), 0);
    for (int y = 6; y < height - 6; ++y) {
      for (int x = 6; x < width - 6; ++x) {
        bool border = (x == 6 || x == width - 7 || y == 6 || y == height - 7);
        size_t i = static_cast<size_t>(y * width + x) * 4;
        if (border) {
          rgba[i + 0] = 110;
          rgba[i + 1] = 132;
          rgba[i + 2] = 235;
          rgba[i + 3] = 190;
        } else {
          rgba[i + 0] = 12;
          rgba[i + 1] = 16;
          rgba[i + 2] = 34;
          rgba[i + 3] = 204;
        }
      }
    }
  }

  void drawText(int x0, int y0, const std::string& text, uint8_t r, uint8_t g, uint8_t b, int scale = 2) {
    int cx = x0;
    for (char ch : text) {
      const uint8_t* glyph = getGlyph5x7(ch);
      for (int col = 0; col < 5; ++col) {
        uint8_t bits = glyph[col];
        for (int row = 0; row < 7; ++row) {
          if ((bits >> row) & 1) {
            for (int sy = 0; sy < scale; ++sy) {
              for (int sx = 0; sx < scale; ++sx) {
                int px = cx + col * scale + sx;
                int py = y0 + row * scale + sy;
                if (px >= 0 && px < width && py >= 0 && py < height) {
                  size_t idx = static_cast<size_t>(py * width + px) * 4;
                  rgba[idx + 0] = r;
                  rgba[idx + 1] = g;
                  rgba[idx + 2] = b;
                  rgba[idx + 3] = 255;
                }
              }
            }
          }
        }
      }
      cx += 6 * scale;
    }
  }

 private:
  static const uint8_t* getGlyph5x7(char c) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    static const uint8_t kSpace[5] = {0x00, 0x00, 0x00, 0x00, 0x00};
    switch (c) {
      case 'A': { static const uint8_t g[5] = {0x7E,0x11,0x11,0x11,0x7E}; return g; }
      case 'B': { static const uint8_t g[5] = {0x7F,0x49,0x49,0x49,0x36}; return g; }
      case 'C': { static const uint8_t g[5] = {0x3E,0x41,0x41,0x41,0x22}; return g; }
      case 'D': { static const uint8_t g[5] = {0x7F,0x41,0x41,0x22,0x1C}; return g; }
      case 'E': { static const uint8_t g[5] = {0x7F,0x49,0x49,0x49,0x41}; return g; }
      case 'F': { static const uint8_t g[5] = {0x7F,0x09,0x09,0x09,0x01}; return g; }
      case 'G': { static const uint8_t g[5] = {0x3E,0x41,0x49,0x49,0x7A}; return g; }
      case 'H': { static const uint8_t g[5] = {0x7F,0x08,0x08,0x08,0x7F}; return g; }
      case 'I': { static const uint8_t g[5] = {0x00,0x41,0x7F,0x41,0x00}; return g; }
      case 'J': { static const uint8_t g[5] = {0x20,0x40,0x41,0x3F,0x01}; return g; }
      case 'K': { static const uint8_t g[5] = {0x7F,0x08,0x14,0x22,0x41}; return g; }
      case 'L': { static const uint8_t g[5] = {0x7F,0x40,0x40,0x40,0x40}; return g; }
      case 'M': { static const uint8_t g[5] = {0x7F,0x02,0x0C,0x02,0x7F}; return g; }
      case 'N': { static const uint8_t g[5] = {0x7F,0x04,0x08,0x10,0x7F}; return g; }
      case 'O': { static const uint8_t g[5] = {0x3E,0x41,0x41,0x41,0x3E}; return g; }
      case 'P': { static const uint8_t g[5] = {0x7F,0x09,0x09,0x09,0x06}; return g; }
      case 'Q': { static const uint8_t g[5] = {0x3E,0x41,0x51,0x21,0x5E}; return g; }
      case 'R': { static const uint8_t g[5] = {0x7F,0x09,0x19,0x29,0x46}; return g; }
      case 'S': { static const uint8_t g[5] = {0x46,0x49,0x49,0x49,0x31}; return g; }
      case 'T': { static const uint8_t g[5] = {0x01,0x01,0x7F,0x01,0x01}; return g; }
      case 'U': { static const uint8_t g[5] = {0x3F,0x40,0x40,0x40,0x3F}; return g; }
      case 'V': { static const uint8_t g[5] = {0x1F,0x20,0x40,0x20,0x1F}; return g; }
      case 'W': { static const uint8_t g[5] = {0x3F,0x40,0x38,0x40,0x3F}; return g; }
      case 'X': { static const uint8_t g[5] = {0x63,0x14,0x08,0x14,0x63}; return g; }
      case 'Y': { static const uint8_t g[5] = {0x07,0x08,0x70,0x08,0x07}; return g; }
      case 'Z': { static const uint8_t g[5] = {0x61,0x51,0x49,0x45,0x43}; return g; }
      case '0': { static const uint8_t g[5] = {0x3E,0x51,0x49,0x45,0x3E}; return g; }
      case '1': { static const uint8_t g[5] = {0x00,0x42,0x7F,0x40,0x00}; return g; }
      case '2': { static const uint8_t g[5] = {0x42,0x61,0x51,0x49,0x46}; return g; }
      case '3': { static const uint8_t g[5] = {0x21,0x41,0x45,0x4B,0x31}; return g; }
      case '4': { static const uint8_t g[5] = {0x18,0x14,0x12,0x7F,0x10}; return g; }
      case '5': { static const uint8_t g[5] = {0x27,0x45,0x45,0x45,0x39}; return g; }
      case '6': { static const uint8_t g[5] = {0x3C,0x4A,0x49,0x49,0x30}; return g; }
      case '7': { static const uint8_t g[5] = {0x01,0x71,0x09,0x05,0x03}; return g; }
      case '8': { static const uint8_t g[5] = {0x36,0x49,0x49,0x49,0x36}; return g; }
      case '9': { static const uint8_t g[5] = {0x06,0x49,0x49,0x29,0x1E}; return g; }
      case ':': { static const uint8_t g[5] = {0x00,0x36,0x36,0x00,0x00}; return g; }
      case '.': { static const uint8_t g[5] = {0x00,0x60,0x60,0x00,0x00}; return g; }
      case ',': { static const uint8_t g[5] = {0x00,0x50,0x30,0x00,0x00}; return g; }
      case '-': { static const uint8_t g[5] = {0x08,0x08,0x08,0x08,0x08}; return g; }
      case '+': { static const uint8_t g[5] = {0x08,0x08,0x3E,0x08,0x08}; return g; }
      case '/': { static const uint8_t g[5] = {0x20,0x10,0x08,0x04,0x02}; return g; }
      case '|': { static const uint8_t g[5] = {0x00,0x00,0x7F,0x00,0x00}; return g; }
      case '%': { static const uint8_t g[5] = {0x23,0x13,0x08,0x64,0x62}; return g; }
      case '[': { static const uint8_t g[5] = {0x00,0x7F,0x41,0x41,0x00}; return g; }
      case ']': { static const uint8_t g[5] = {0x00,0x41,0x41,0x7F,0x00}; return g; }
      case '(': { static const uint8_t g[5] = {0x00,0x1C,0x22,0x41,0x00}; return g; }
      case ')': { static const uint8_t g[5] = {0x00,0x41,0x22,0x1C,0x00}; return g; }
      default: return kSpace;
    }
  }
};
