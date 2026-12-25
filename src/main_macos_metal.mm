// BLACKWELL COSMOS v2.0 — Native Apple Silicon (M1 / M2 / M3 / M4 / M5) macOS Metal 3 Engine
// Compiles directly with built-in Apple frameworks (zero third-party libraries required):
//   clang++ -std=c++20 -O3 -fobjc-arc -arch arm64 -Iinclude src/main_macos_metal.mm \
//     -framework Cocoa -framework Metal -framework QuartzCore -framework AudioToolbox -o bin/BlackwellCosmos

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "app_options.hpp"
#include "bitmap_hud.hpp"
#include "harmonices_import.hpp"
#include "metal_blackwell_shaders.hpp"
#include "portable_synth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kMaxGpuParticles = 1048576;
constexpr uint32_t kMaxBodies = 64;
constexpr uint32_t kMaxRibbons = 32000;
constexpr int kGridDim = 128;
constexpr int kGridVoxels = kGridDim * kGridDim * kGridDim;
constexpr int kRhoPyramidFloats = 2097152 + 262144 + 32768 + 4096;

constexpr uint32_t kOff128 = 0;
constexpr uint32_t kOff64  = 2097152;
constexpr uint32_t kOff32  = 2097152 + 262144;
constexpr uint32_t kOff16  = 2097152 + 262144 + 32768;

struct Mat4 { float m[16]{}; };

Mat4 mat4Identity() {
  Mat4 r{};
  r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
  return r;
}

// Metal [0, 1] ZO perspective matrix
Mat4 mat4PerspectiveMetal(float fovY, float aspect, float zn, float zf) {
  float f = 1.0f / std::tan(fovY * 0.5f);
  Mat4 r{};
  r.m[0] = f / std::max(0.1f, aspect);
  r.m[5] = f;
  r.m[10] = zf / (zn - zf);
  r.m[11] = -1.0f;
  r.m[14] = (zf * zn) / (zn - zf);
  return r;
}

Mat4 mat4LookAt(Vec3f eye, Vec3f target, Vec3f upHint) {
  float fx = target.x - eye.x, fy = target.y - eye.y, fz = target.z - eye.z;
  float fl = std::max(1e-5f, std::sqrt(fx*fx + fy*fy + fz*fz));
  fx /= fl; fy /= fl; fz /= fl;
  float rx = fy * upHint.z - fz * upHint.y;
  float ry = fz * upHint.x - fx * upHint.z;
  float rz = fx * upHint.y - fy * upHint.x;
  float rl = std::sqrt(rx*rx + ry*ry + rz*rz);
  if (rl < 1e-5f) { rx = 1; ry = 0; rz = 0; rl = 1; }
  rx /= rl; ry /= rl; rz /= rl;
  float ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;

  Mat4 r{};
  r.m[0] = rx; r.m[4] = ry; r.m[8]  = rz; r.m[12] = -(rx*eye.x + ry*eye.y + rz*eye.z);
  r.m[1] = ux; r.m[5] = uy; r.m[9]  = uz; r.m[13] = -(ux*eye.x + uy*eye.y + uz*eye.z);
  r.m[2] = -fx; r.m[6] = -fy; r.m[10] = -fz; r.m[14] = (fx*eye.x + fy*eye.y + fz*eye.z);
  r.m[15] = 1.0f;
  return r;
}

Mat4 mat4Mul(const Mat4& a, const Mat4& b) {
  Mat4 out{};
  for (int c = 0; c < 4; ++c)
    for (int r = 0; r < 4; ++r)
      out.m[c*4 + r] = a.m[0*4+r]*b.m[c*4+0] + a.m[1*4+r]*b.m[c*4+1] + a.m[2*4+r]*b.m[c*4+2] + a.m[3*4+r]*b.m[c*4+3];
  return out;
}

Mat4 mat4Invert(const Mat4& m_in) {
  const float* m = m_in.m;
  Mat4 out{};
  double b00 = (double)m[0]*m[5] - (double)m[1]*m[4], b01 = (double)m[0]*m[6] - (double)m[2]*m[4];
  double b02 = (double)m[0]*m[7] - (double)m[3]*m[4], b03 = (double)m[1]*m[6] - (double)m[2]*m[5];
  double b04 = (double)m[1]*m[7] - (double)m[3]*m[5], b05 = (double)m[2]*m[7] - (double)m[3]*m[6];
  double b06 = (double)m[8]*m[13] - (double)m[9]*m[12], b07 = (double)m[8]*m[14] - (double)m[10]*m[12];
  double b08 = (double)m[8]*m[15] - (double)m[11]*m[12], b09 = (double)m[9]*m[14] - (double)m[10]*m[13];
  double b10 = (double)m[9]*m[15] - (double)m[11]*m[13], b11 = (double)m[10]*m[15] - (double)m[11]*m[14];
  double det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
  if (std::abs(det) < 1e-12) return mat4Identity();
  double invDet = 1.0 / det;
  out.m[0]  = (float)((m[5]*b11 - m[6]*b10 + m[7]*b09) * invDet);
  out.m[1]  = (float)((m[2]*b10 - m[1]*b11 - m[3]*b09) * invDet);
  out.m[2]  = (float)((m[13]*b05 - m[14]*b04 + m[15]*b03) * invDet);
  out.m[3]  = (float)((m[10]*b04 - m[9]*b05 - m[11]*b03) * invDet);
  out.m[4]  = (float)((m[6]*b08 - m[4]*b11 - m[7]*b07) * invDet);
  out.m[5]  = (float)((m[0]*b11 - m[2]*b08 + m[3]*b07) * invDet);
  out.m[6]  = (float)((m[14]*b02 - m[12]*b05 - m[15]*b01) * invDet);
  out.m[7]  = (float)((m[8]*b05 - m[10]*b02 + m[11]*b01) * invDet);
  out.m[8]  = (float)((m[4]*b10 - m[5]*b08 + m[7]*b06) * invDet);
  out.m[9]  = (float)((m[1]*b08 - m[0]*b10 - m[3]*b06) * invDet);
  out.m[10] = (float)((m[12]*b04 - m[13]*b02 + m[15]*b00) * invDet);
  out.m[11] = (float)((m[9]*b02 - m[8]*b04 - m[11]*b00) * invDet);
  out.m[12] = (float)((m[5]*b07 - m[4]*b09 - m[6]*b06) * invDet);
  out.m[13] = (float)((m[0]*b09 - m[1]*b07 + m[2]*b06) * invDet);
  out.m[14] = (float)((m[13]*b01 - m[12]*b03 - m[14]*b00) * invDet);
  out.m[15] = (float)((m[8]*b03 - m[9]*b01 + m[10]*b00) * invDet);
  return out;
}

Vec3f unprojectScreenToPlaneZ(int mx, int my, int winW, int winH,
                              const Mat4& invViewProj, Vec3f camEye, float planeZ) {
  float nx = (2.0f * static_cast<float>(mx)) / std::max(1, winW) - 1.0f;
  float ny = 1.0f - (2.0f * static_cast<float>(my)) / std::max(1, winH);
  const float* m = invViewProj.m;
  float x = m[0]*nx + m[4]*ny + m[8]*1.0f + m[12];
  float y = m[1]*nx + m[5]*ny + m[9]*1.0f + m[13];
  float z = m[2]*nx + m[6]*ny + m[10]*1.0f + m[14];
  float w = m[3]*nx + m[7]*ny + m[11]*1.0f + m[15];
  float invW = (std::abs(w) > 1e-6f) ? (1.0f / w) : 1.0f;
  float dx = x*invW - camEye.x, dy = y*invW - camEye.y, dz = z*invW - camEye.z;
  float len = std::max(1e-5f, std::sqrt(dx*dx + dy*dy + dz*dz));
  dx /= len; dy /= len; dz /= len;
  float t = 750.0f;
  if (std::abs(dz) > 0.035f) {
    float tp = (planeZ - camEye.z) / dz;
    if (tp > 15.0f && tp < 3600.0f) t = tp;
  }
  return {std::clamp(camEye.x + dx*t, -620.0f, 620.0f),
          std::clamp(camEye.y + dy*t, -620.0f, 620.0f),
          planeZ};
}

constexpr size_t kSphereVertBytes = 24; // SphereVert in the shaders

void buildSphereMesh(std::vector<float>& verts, std::vector<uint32_t>& indices, int stacks, int slices) {
  constexpr float kPi = 3.14159265359f;
  for (int i = 0; i <= stacks; ++i) {
    float phi = (static_cast<float>(i) / stacks) * kPi;
    for (int j = 0; j <= slices; ++j) {
      float theta = (static_cast<float>(j) / slices) * 2.0f * kPi;
      float x = std::sin(phi) * std::cos(theta);
      float y = std::sin(phi) * std::sin(theta);
      float z = std::cos(phi);
      const float vert[] = {x, y, z, x, y, z}; // Position, normal
      static_assert(sizeof(vert) == kSphereVertBytes);
      verts.insert(verts.end(), std::begin(vert), std::end(vert));
    }
  }
  for (int i = 0; i < stacks; ++i) {
    for (int j = 0; j < slices; ++j) {
      uint32_t a = i * (slices + 1) + j;
      uint32_t b = a + slices + 1;
      indices.insert(indices.end(), {a, b, a + 1, b, b + 1, a + 1});
    }
  }
}

std::string formatWithCommas(uint32_t val) {
  std::string s = std::to_string(val);
  int ins = static_cast<int>(s.length()) - 3;
  while (ins > 0) { s.insert(static_cast<size_t>(ins), ","); ins -= 3; }
  return s;
}

struct SimParamsMtl {
  float gridOriginInvH[4];
  float hubAndDt[4];
  uint32_t counts[4];
  float scales[4];
  float extra[4];
  float display[4];
};

struct LevelParamsMtl {
  uint32_t dims[4];
  float metric[4];
};

struct BlastParamsMtl {
  float centerRad[4];
  float growthCount[4];
};

struct CameraUniformsMtl {
  float viewProj[16];
  float invViewProj[16];
  float camEyeTime[4];
  float hubBodyCount[4];
  float viewportOpts[4];
  float postOpts[4];
};

// Sizes of the structs shared with the Metal shaders, which assert the same values
constexpr size_t kGpuBodyBytes = 64, kRibbonBytes = 48;
constexpr size_t kGpuBodyFloats = kGpuBodyBytes / sizeof(float), kRibbonFloats = kRibbonBytes / sizeof(float);
static_assert(sizeof(SimParamsMtl) == 96);
static_assert(sizeof(LevelParamsMtl) == 32);
static_assert(sizeof(BlastParamsMtl) == 32);
static_assert(sizeof(CameraUniformsMtl) == 192);
static_assert(kGpuBodyFloats == 16 && kRibbonFloats == 12);

} // namespace

@interface CosmosMetalView : NSView
@property(nonatomic, strong) CAMetalLayer* metalLayer;
@end

@implementation CosmosMetalView
+ (Class)layerClass { return [CAMetalLayer class]; }
- (instancetype)initWithFrame:(NSRect)frame {
  if ((self = [super initWithFrame:frame])) {
    self.wantsLayer = YES;
    _metalLayer = [CAMetalLayer layer];
    _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    _metalLayer.framebufferOnly = YES;
    self.layer = _metalLayer;
  }
  return self;
}
- (BOOL)acceptsFirstResponder { return YES; }
@end

int main(int argc, char** argv) {
  @autoreleasepool {
    CommonOptions options;
    bool checkShadersOnly = false; // Build every GPU pipeline, then exit without opening a window
    bool useRetina = true;

    for (int i = 1; i < argc; ++i) {
      if (parseCommonOption(argc, argv, i, options)) continue;
      std::string a = argv[i];
      if (a == "--check-shaders") checkShadersOnly = true;
      else if (a == "--no-retina") useRetina = false;
    }
    uint32_t activeParticles = options.particles;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::fprintf(stderr, "Error: Apple Metal GPU device unavailable.\n");
      return 1;
    }
    id<MTLCommandQueue> queue = [device newCommandQueue];
    std::string gpuName = [[device name] UTF8String];
    uint64_t unifiedMaxMiB = [device recommendedMaxWorkingSetSize] / (1024 * 1024);
    std::printf("BLACKWELL COSMOS v2.0 (Apple Metal 3) initialized on: %s (%llu MiB Unified Memory)\n",
                gpuName.c_str(), static_cast<unsigned long long>(unifiedMaxMiB));

    // Compile Metal 3 Shader Library from source at startup
    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:MetalBlackwellShaders::kMetalSource]
                                              options:opts
                                                error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal shader compile error:\n%s\n", [[err localizedDescription] UTF8String]);
      return 1;
    }

    int pipelineCount = 0;
    auto getFunction = [&](NSString* fnName) -> id<MTLFunction> {
      id<MTLFunction> fn = [lib newFunctionWithName:fnName];
      if (!fn) {
        std::fprintf(stderr, "Metal shader function not found: %s\n", [fnName UTF8String]);
        std::exit(1);
      }
      return fn;
    };

    auto makeCompute = [&](NSString* fnName) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = getFunction(fnName);
      NSError* pErr = nil;
      id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pErr];
      if (!pso) {
        std::fprintf(stderr, "Metal compute pipeline error [%s]: %s\n",
                     [fnName UTF8String], [[pErr localizedDescription] UTF8String]);
        std::exit(1);
      }
      ++pipelineCount;
      return pso;
    };

    auto psoClear     = makeCompute(@"csGridClear");
    auto psoDeposit   = makeCompute(@"csGridDeposit");
    auto psoFluidL0   = makeCompute(@"csGridFluidL0");
    auto psoRestrict  = makeCompute(@"csMgRestrict");
    auto psoCoarse16  = makeCompute(@"csCoarseExact16");
    auto psoProlong   = makeCompute(@"csMgProlong");
    auto psoJacobi    = makeCompute(@"csPoissonJacobi");
    auto psoStep      = makeCompute(@"csParticleStep");
    auto psoSupernova = makeCompute(@"csSupernovaBlast");

    auto makeRender = [&](NSString* vs, NSString* fs, MTLPixelFormat colorFmt,
                          MTLPixelFormat depthFmt, int blendMode) -> id<MTLRenderPipelineState> {
      MTLRenderPipelineDescriptor* rd = [[MTLRenderPipelineDescriptor alloc] init];
      rd.vertexFunction = getFunction(vs);
      rd.fragmentFunction = getFunction(fs);
      rd.colorAttachments[0].pixelFormat = colorFmt;
      rd.depthAttachmentPixelFormat = depthFmt;
      if (blendMode == 1) { // Additive HDR
        rd.colorAttachments[0].blendingEnabled = YES;
        rd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
        rd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        rd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        rd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
      } else if (blendMode == 2) { // Alpha UI blend
        rd.colorAttachments[0].blendingEnabled = YES;
        rd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        rd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        rd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        rd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
      }
      NSError* rErr = nil;
      id<MTLRenderPipelineState> rpso = [device newRenderPipelineStateWithDescriptor:rd error:&rErr];
      if (!rpso) {
        std::fprintf(stderr, "Metal render pipeline error [%s + %s]: %s\n",
                     [vs UTF8String], [fs UTF8String], [[rErr localizedDescription] UTF8String]);
        std::exit(1);
      }
      ++pipelineCount;
      return rpso;
    };

    auto rpsoBg        = makeRender(@"vsFullscreen", @"fsKerrSpacetimeBg", MTLPixelFormatRGBA16Float, MTLPixelFormatInvalid, 0);
    auto rpsoCopy      = makeRender(@"vsFullscreen", @"fsCopy",            MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, 0);
    auto rpsoSphere    = makeRender(@"vsSphere",     @"fsSphere",          MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, 0);
    auto rpsoParticles = makeRender(@"vsParticles",  @"fsParticles",       MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, 1);
    auto rpsoRibbon    = makeRender(@"vsRibbon",     @"fsRibbon",          MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, 1);
    auto rpsoBloom     = makeRender(@"vsFullscreen", @"fsBloomBlur",       MTLPixelFormatRGBA16Float, MTLPixelFormatInvalid,      0);
    auto rpsoComposite = makeRender(@"vsFullscreen", @"fsComposite",       MTLPixelFormatBGRA8Unorm,  MTLPixelFormatInvalid,      0);
    auto rpsoHud       = makeRender(@"vsFullscreen", @"fsHudOverlay",      MTLPixelFormatBGRA8Unorm,  MTLPixelFormatInvalid,      2);

    if (checkShadersOnly) {
      std::printf("Metal shader check passed: %d pipelines built.\n", pipelineCount);
      return 0;
    }

    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    [NSApp finishLaunching]; // This app runs its own event loop instead of [NSApp run]

    int winW = 1560, winH = 920;
    NSRect rect = NSMakeRect(60, 60, winW, winH);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    NSWindow* window = [[NSWindow alloc] initWithContentRect:rect
                                                   styleMask:style
                                                     backing:NSBackingStoreBuffered
                                                       defer:NO];
    [window setTitle:@"BLACKWELL COSMOS v2.0 — Native Apple Silicon Metal 3 Astrophysics Studio"];
    [window setAcceptsMouseMovedEvents:YES];
    [window setReleasedWhenClosed:NO];

    CosmosMetalView* view = [[CosmosMetalView alloc] initWithFrame:rect];
    view.metalLayer.device = device;
    [window setContentView:view];
    [window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    MTLDepthStencilDescriptor* ddWrite = [[MTLDepthStencilDescriptor alloc] init];
    ddWrite.depthCompareFunction = MTLCompareFunctionLess;
    ddWrite.depthWriteEnabled = YES;
    id<MTLDepthStencilState> depthWriteState = [device newDepthStencilStateWithDescriptor:ddWrite];

    MTLDepthStencilDescriptor* ddRead = [[MTLDepthStencilDescriptor alloc] init];
    ddRead.depthCompareFunction = MTLCompareFunctionLess;
    ddRead.depthWriteEnabled = NO;
    id<MTLDepthStencilState> depthReadState = [device newDepthStencilStateWithDescriptor:ddRead];

    MTLDepthStencilDescriptor* ddOff = [[MTLDepthStencilDescriptor alloc] init];
    ddOff.depthCompareFunction = MTLCompareFunctionAlways;
    ddOff.depthWriteEnabled = NO;
    id<MTLDepthStencilState> depthOffState = [device newDepthStencilStateWithDescriptor:ddOff];

    MTLSamplerDescriptor* linDesc = [[MTLSamplerDescriptor alloc] init];
    linDesc.minFilter = MTLSamplerMinMagFilterLinear;
    linDesc.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> linSampler = [device newSamplerStateWithDescriptor:linDesc];

    MTLSamplerDescriptor* nearDesc = [[MTLSamplerDescriptor alloc] init];
    nearDesc.minFilter = MTLSamplerMinMagFilterNearest;
    nearDesc.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> nearSampler = [device newSamplerStateWithDescriptor:nearDesc];

    // Allocate Unified Memory buffers (MTLResourceStorageModeShared on Apple Silicon M1-M5!)
    id<MTLBuffer> bufPos       = [device newBufferWithLength:kMaxGpuParticles * 16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufVel       = [device newBufferWithLength:kMaxGpuParticles * 16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufBodies    = [device newBufferWithLength:kMaxBodies * kGpuBodyBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufGridAccum = [device newBufferWithLength:static_cast<size_t>(kGridVoxels) * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bufGridFluid = [device newBufferWithLength:static_cast<size_t>(kGridVoxels) * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bufRhoPyr    = [device newBufferWithLength:static_cast<size_t>(kRhoPyramidFloats) * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bufPhiA      = [device newBufferWithLength:static_cast<size_t>(kGridVoxels) * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bufPhiB      = [device newBufferWithLength:static_cast<size_t>(kGridVoxels) * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bufRibbons   = [device newBufferWithLength:kMaxRibbons * kRibbonBytes options:MTLResourceStorageModeShared];

    std::vector<float> sphereVerts;
    std::vector<uint32_t> sphereIdx;
    buildSphereMesh(sphereVerts, sphereIdx, 24, 36);
    id<MTLBuffer> bufSphereV = [device newBufferWithBytes:sphereVerts.data() length:sphereVerts.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufSphereI = [device newBufferWithBytes:sphereIdx.data() length:sphereIdx.size() * 4 options:MTLResourceStorageModeShared];

    BitmapHudBuffer hud(winW, winH);
    id<MTLTexture> texHdr = nil, texDepth = nil, texBloomA = nil, texBloomB = nil, texHud = nil, texBg = nil;
    int fboW = 0, fboH = 0;    // Points: HUD, mouse, aspect ratio, ray-traced background
    float displayScale = 0.0f; // Pixels per point (2 on Retina displays)
    bool uiDirty = true;

    auto ensureTargets = [&](int w, int h, float scale) {
      w = std::max(64, w); h = std::max(64, h);
      if (w == fboW && h == fboH && scale == displayScale && texHdr != nil) return;
      fboW = w; fboH = h; displayScale = scale;
      const int pixW = static_cast<int>(fboW * scale), pixH = static_cast<int>(fboH * scale);
      view.metalLayer.contentsScale = scale;
      view.metalLayer.drawableSize = CGSizeMake(pixW, pixH);
      hud.resize(fboW, fboH);
      uiDirty = true;

      auto mkTex = [&](MTLPixelFormat fmt, int tw, int th, MTLTextureUsage usage) {
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:tw height:th mipmapped:NO];
        td.usage = usage;
        if (fmt != MTLPixelFormatRGBA8Unorm) {
          td.storageMode = MTLStorageModePrivate;
        }
        return [device newTextureWithDescriptor:td];
      };
      MTLTextureUsage rtSample = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      texBg     = mkTex(MTLPixelFormatRGBA16Float, fboW, fboH, rtSample);
      texHdr    = mkTex(MTLPixelFormatRGBA16Float, pixW, pixH, rtSample);
      texDepth  = mkTex(MTLPixelFormatDepth32Float, pixW, pixH, MTLTextureUsageRenderTarget);
      texBloomA = mkTex(MTLPixelFormatRGBA16Float, std::max(32, pixW / 2), std::max(32, pixH / 2), rtSample);
      texBloomB = mkTex(MTLPixelFormatRGBA16Float, std::max(32, pixW / 2), std::max(32, pixH / 2), rtSample);
      texHud    = mkTex(MTLPixelFormatRGBA8Unorm, fboW, fboH, MTLTextureUsageShaderRead);
    };

    PortableSynthesizer synth;
    synth.start();

    std::vector<BlackwellPreset> presets = buildBlackwellPresets();
    if (!options.importArg.empty()) {
      BlackwellPreset imp;
      std::string error;
      if (importHarmonicesUniverse(options.importArg, imp, &error)) presets.insert(presets.begin(), imp);
      else std::fprintf(stderr, "Warning: --import failed: %s. Starting with the built-in worlds.\n", error.c_str());
    }
    int presetIdx = std::clamp(options.presetOneBased - 1, 0, static_cast<int>(presets.size()) - 1);
    std::vector<MassiveBody> bodies;
    std::vector<SupernovaRing> blastRings;

    static const float kPalette[6][3] = {
        {1.00f, 0.72f, 0.18f}, {0.32f, 0.88f, 0.62f}, {0.42f, 0.68f, 1.00f},
        {0.98f, 0.36f, 0.44f}, {0.82f, 0.48f, 1.00f}, {1.00f, 0.86f, 0.42f},
    };

    auto seedParticlesForPreset = [&](const BlackwellPreset& p) {
      bodies = p.bodies;
      blastRings.clear();
      float* initPos = static_cast<float*>([bufPos contents]);
      float* initVel = static_cast<float*>([bufVel contents]);
      std::mt19937 rng(20261224 + presetIdx * 97);
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);
      std::normal_distribution<float> gauss(0.0f, 1.0f);

      if (p.dualGalaxyCollision && bodies.size() >= 2) {
        for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
          bool galB = (i >= kMaxGpuParticles / 2);
          const auto& core = bodies[galB ? 1 : 0];
          float tiltX = galB ? -0.34f : 0.42f, tiltY = galB ? 0.38f : -0.22f;
          float cx = std::cos(tiltX), sx = std::sin(tiltX), cy = std::cos(tiltY), sy = std::sin(tiltY);
          float r = p.diskInnerR + std::pow(u01(rng), 0.78f) * (p.diskOuterR - p.diskInnerR);
          float spiral = std::log(std::max(10.0f, r) / 28.0f) * 2.55f + ((i & 1) ? 3.14159265f : 0.0f);
          float ang = spiral + gauss(rng) * (0.28f + 0.38f * (r / p.diskOuterR));
          float lz = gauss(rng) * (p.diskThickness * (0.25f + 0.65f * (r / p.diskOuterR)));
          float lx = r * std::cos(ang), ly = r * std::sin(ang);
          float vc = std::sqrt((static_cast<float>(core.mass) + 3200.0f * (r / p.diskOuterR)) / std::max(18.0f, r));
          float lvx = -std::sin(ang) * vc, lvy = std::cos(ang) * vc;
          auto rot3 = [&](float x, float y, float z, float& ox, float& oy, float& oz) {
            float y1 = y * cx - z * sx, z1 = y * sx + z * cx;
            ox = x * cy + z1 * sy; oy = y1; oz = -x * sy + z1 * cy;
          };
          float wx, wy, wz, wvx, wvy, wvz;
          rot3(lx, ly, lz, wx, wy, wz);
          rot3(lvx, lvy, 0.0f, wvx, wvy, wvz);
          initPos[i*4+0] = (float)core.px + wx; initPos[i*4+1] = (float)core.py + wy;
          initPos[i*4+2] = (float)core.pz + wz; initPos[i*4+3] = galB ? -1.0f : 1.0f;
          initVel[i*4+0] = (float)core.vx + wvx; initVel[i*4+1] = (float)core.vy + wvy;
          initVel[i*4+2] = (float)core.vz + wvz; initVel[i*4+3] = 0.35f + 0.30f * (1.0f - r / p.diskOuterR);
        }
      } else {
        double hubM = 0.0, hx = 0.0, hy = 0.0, hz = 0.0;
        for (const auto& b : bodies) if (b.kind == 0 || bodies.size() <= 3) {
          hubM += b.mass; hx += b.mass * b.px; hy += b.mass * b.py; hz += b.mass * b.pz;
        }
        if (hubM <= 0.0) hubM = 20000.0; else { hx /= hubM; hy /= hubM; hz /= hubM; }
        for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
          float r = p.diskInnerR + std::pow(u01(rng), 0.82f) * (p.diskOuterR - p.diskInnerR);
          float ang = u01(rng) * 6.2831853f;
          float tilt = 0.12f * std::sin(ang + r * 0.008f);
          float z = gauss(rng) * (p.diskThickness * (0.25f + 0.75f * (r / p.diskOuterR))) + r * tilt;
          float dir = (p.counterRotateOuterDisk && r > 200.0f) ? -1.0f : 1.0f;
          float speed = std::sqrt((static_cast<float>(hubM) + 2200.0f * (r / p.diskOuterR)) / std::max(20.0f, r));
          initPos[i*4+0] = (float)hx + r * std::cos(ang); initPos[i*4+1] = (float)hy + r * std::sin(ang);
          initPos[i*4+2] = (float)hz + z; initPos[i*4+3] = dir;
          initVel[i*4+0] = -std::sin(ang) * speed * dir; initVel[i*4+1] = std::cos(ang) * speed * dir;
          initVel[i*4+2] = std::cos(ang) * speed * tilt * 0.35f; initVel[i*4+3] = std::clamp(speed * 0.025f, 0.2f, 0.95f);
        }
        for (int s = 0; s < 45; ++s) {
          stepYoshida4_3D(bodies, 0.025, 1.0, p.softening);
          for (auto& b : bodies) b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
        }
      }
    };

    seedParticlesForPreset(presets[presetIdx]);

    float camYaw = -0.52f;
    float camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f;
    float camDist = presets[presetIdx].dualGalaxyCollision ? 740.0f : 610.0f;
    float simSpeedMul = 1.0f;
    bool autoSpin = true, paused = false, showGrid = true, showBloom = true, showHud = true;
    bool enableSelfGravity = true, enableSphShocks = true, vsyncEnabled = false;
    view.metalLayer.displaySyncEnabled = NO;
    int kerrMode = 2;

    enum class SandboxTool : int { OrbitCam = 0, SlingBlackHole = 1, SlingPulsar = 2, ClickSupernova = 3 };
    SandboxTool activeTool = SandboxTool::OrbitCam;
    bool draggingCamera = false, aimingSlingshot = false;
    SandboxTool aimingWeapon = SandboxTool::SlingBlackHole;
    Vec3f slingSpawn3D{0,0,0}, slingTarget3D{0,0,0}, hubPos{0,0,0}, camEye{0,-610,200};
    Mat4 invViewProj = mat4Identity();
    int hoverBtnId = -1, pressedBtnId = -1, rogueCounter = 1;
    double lastMouseX = 0, lastMouseY = 0;

    enum UiActionId : int {
      BTN_TOGGLE_HUD = 1, BTN_PLAY_PAUSE = 2,
      BTN_SPEED_05 = 3, BTN_SPEED_10 = 4, BTN_SPEED_20 = 5, BTN_SPEED_40 = 6,
      BTN_PART_131K = 10, BTN_PART_262K = 11, BTN_PART_524K = 12, BTN_PART_1M = 13,
      BTN_AUTO_ORBIT = 20, BTN_ZOOM_IN = 21, BTN_ZOOM_OUT = 22, BTN_SPACETIME = 23,
      BTN_BLOOM = 24, BTN_AUDIO = 25, BTN_VSYNC = 26, BTN_RESEED = 30, BTN_RECENTER = 31, BTN_QUIT = 32,
      BTN_SELF_GRAV = 40, BTN_SPH_SHOCK = 41, BTN_KERR_MODE = 42,
      BTN_TOOL_ORBIT = 50, BTN_TOOL_BH = 51, BTN_TOOL_PULSAR = 52, BTN_TOOL_NOVA = 53,
      BTN_FIRE_RANDOM_BH = 54, BTN_BOOM_NOVA = 55, BTN_CLEAR_ROGUES = 56, BTN_PRESET_BASE = 100
    };

    bool running = true;

    auto detonateSupernovaAt = [&](Vec3f bp, bool spawnRemnant) {
      blastRings.push_back(SupernovaRing{bp});
      synth.triggerSupernovaBoom(std::clamp((bp.x - hubPos.x) / 320.0f, -0.75f, 0.75f));
      if (spawnRemnant && bodies.size() < kMaxBodies - 1) {
        MassiveBody rem{"Remnant Pulsar #" + std::to_string(rogueCounter++), 0, 2600.0, 5.8f, bp.x, bp.y, bp.z, 0, 0, 4.0, 2, 12};
        rem.isPulsar = true; rem.isRogue = true; rem.pulseGlow = 2.0f;
        bodies.push_back(rem);
      }
    };

    auto launchRogueObject = [&](Vec3f sp, Vec3f lv, bool bh) {
      if (bodies.size() >= kMaxBodies - 1) {
        for (auto it = bodies.begin(); it != bodies.end(); ++it) if (it->isRogue) { bodies.erase(it); break; }
      }
      MassiveBody rb{(bh ? "Rogue Kerr BH #" : "Rogue Magnetar #") + std::to_string(rogueCounter++),
                     0, bh ? 12500.0 : 5400.0, bh ? 14.5f : 6.4f, sp.x, sp.y, sp.z, lv.x, lv.y, lv.z, bh ? 0 : 2, bh ? -12 : 9};
      rb.isBlackHole = bh; rb.isPulsar = !bh; rb.isRogue = true; rb.kerrSpin = 0.94f; rb.pulseGlow = 1.8f;
      bodies.push_back(rb);
      synth.triggerGravitationalChirp(std::clamp((sp.x - hubPos.x) / 320.0f, -0.75f, 0.75f), bh);
      uiDirty = true;
    };

    auto triggerUiAction = [&](int id) {
      if (id >= BTN_PRESET_BASE && id < BTN_PRESET_BASE + static_cast<int>(presets.size())) {
        presetIdx = id - BTN_PRESET_BASE;
        seedParticlesForPreset(presets[presetIdx]);
        camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f;
        camDist = presets[presetIdx].dualGalaxyCollision ? 740.0f : 610.0f;
        uiDirty = true;
        return;
      }
      switch (id) {
        case BTN_TOGGLE_HUD: showHud = !showHud; break;
        case BTN_PLAY_PAUSE: paused = !paused; break;
        case BTN_SPEED_05: simSpeedMul = 0.5f; break;
        case BTN_SPEED_10: simSpeedMul = 1.0f; break;
        case BTN_SPEED_20: simSpeedMul = 2.0f; break;
        case BTN_SPEED_40: simSpeedMul = 4.0f; break;
        case BTN_PART_131K: activeParticles = 131072; break;
        case BTN_PART_262K: activeParticles = 262144; break;
        case BTN_PART_524K: activeParticles = 524288; break;
        case BTN_PART_1M: activeParticles = 1048576; break;
        case BTN_AUTO_ORBIT: autoSpin = !autoSpin; break;
        case BTN_ZOOM_IN: camDist = std::max(115.0f, camDist * 0.80f); break;
        case BTN_ZOOM_OUT: camDist = std::min(2800.0f, camDist * 1.25f); break;
        case BTN_SPACETIME: showGrid = !showGrid; break;
        case BTN_BLOOM: showBloom = !showBloom; break;
        case BTN_AUDIO: synth.toggleMute(); break;
        case BTN_VSYNC: vsyncEnabled = !vsyncEnabled; view.metalLayer.displaySyncEnabled = vsyncEnabled; break;
        case BTN_SELF_GRAV: enableSelfGravity = !enableSelfGravity; break;
        case BTN_SPH_SHOCK: enableSphShocks = !enableSphShocks; break;
        case BTN_KERR_MODE: kerrMode = (kerrMode + 1) % 3; break;
        case BTN_TOOL_ORBIT: activeTool = SandboxTool::OrbitCam; break;
        case BTN_TOOL_BH: activeTool = SandboxTool::SlingBlackHole; break;
        case BTN_TOOL_PULSAR: activeTool = SandboxTool::SlingPulsar; break;
        case BTN_TOOL_NOVA: activeTool = SandboxTool::ClickSupernova; break;
        case BTN_FIRE_RANDOM_BH: {
          float ang = rogueCounter * 2.15f;
          Vec3f sp{hubPos.x + std::cos(ang)*370.0f, hubPos.y + std::sin(ang)*370.0f, hubPos.z + 22.0f};
          Vec3f tg{hubPos.x - std::sin(ang)*75.0f, hubPos.y + std::cos(ang)*75.0f, hubPos.z};
          launchRogueObject(sp, {(tg.x - sp.x)*0.14f, (tg.y - sp.y)*0.14f, -3.5f}, true);
          paused = false; break;
        }
        case BTN_BOOM_NOVA: {
          float ang = rogueCounter++ * 1.85f;
          detonateSupernovaAt({hubPos.x + std::cos(ang)*165.0f, hubPos.y + std::sin(ang)*165.0f, hubPos.z}, true);
          paused = false; break;
        }
        case BTN_CLEAR_ROGUES:
          bodies.erase(std::remove_if(bodies.begin(), bodies.end(), [](const MassiveBody& b){ return b.isRogue; }), bodies.end());
          blastRings.clear(); break;
        case BTN_RESEED: seedParticlesForPreset(presets[presetIdx]); break;
        case BTN_RECENTER:
          camYaw = -0.52f; camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f;
          camDist = presets[presetIdx].dualGalaxyCollision ? 740.0f : 610.0f; autoSpin = true; break;
        case BTN_QUIT: running = false; break;
        default: break;
      }
      uiDirty = true;
    };

    auto tPrev = std::chrono::steady_clock::now();
    auto tFpsStart = tPrev;
    int fpsFrames = 0, renderedFrames = 0;
    float displayFps = 120.0f, displayMs = 8.3f;
    double simTime = 0.0;

    // The CPU rewrites the body, ribbon, HUD and (when re-seeding) particle data that a frame reads, so each
    // frame waits for the previous one to finish on the GPU first.
    id<MTLCommandBuffer> lastCmd = nil;
    bool gpuErrorReported = false;
    auto finishLastFrame = [&]() {
      if (!lastCmd) return;
      [lastCmd waitUntilCompleted];
      if (lastCmd.status == MTLCommandBufferStatusError && !gpuErrorReported) {
        gpuErrorReported = true;
        std::fprintf(stderr, "Metal GPU error: %s\n", [[lastCmd.error localizedDescription] UTF8String]);
      }
      lastCmd = nil;
    };

    // Kept apart from `running`, which C++ lambdas hold by reference: a block would move the variable.
    __block bool windowClosed = false;
    id closeObserver = [[NSNotificationCenter defaultCenter] addObserverForName:NSWindowWillCloseNotification
                                                                         object:window
                                                                          queue:nil
                                                                     usingBlock:^(NSNotification*) { windowClosed = true; }];
    auto isHidden = [&] { return [window isMiniaturized] || [NSApp isHidden]; };

    while (running && !windowClosed) {
      @autoreleasepool {
        finishLastFrame(); // Before input: buttons can re-seed the particles
        NSEvent* ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:(isHidden() ? [NSDate dateWithTimeIntervalSinceNow:0.1] : [NSDate distantPast])
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES])) {
          NSPoint loc = [view convertPoint:[ev locationInWindow] fromView:nil];
          int mx = static_cast<int>(loc.x);
          int my = static_cast<int>(view.bounds.size.height - loc.y); // Top-left pixel origin!

          // Mouse events outside the scene (title bar, window edges) belong to the system,
          // unless they continue a press, camera drag or aim that began in the scene.
          const bool isPress = ev.type == NSEventTypeLeftMouseDown || ev.type == NSEventTypeRightMouseDown;
          const bool isMouse = isPress || ev.type == NSEventTypeLeftMouseUp || ev.type == NSEventTypeRightMouseUp ||
                               ev.type == NSEventTypeLeftMouseDragged || ev.type == NSEventTypeRightMouseDragged ||
                               ev.type == NSEventTypeMouseMoved || ev.type == NSEventTypeScrollWheel;
          const bool inScene = [ev window] == window && NSPointInRect(loc, view.bounds);
          if (isMouse && !inScene && pressedBtnId < 0 && !draggingCamera && !aimingSlingshot) {
            if (hoverBtnId >= 0) { hoverBtnId = -1; uiDirty = true; }
            [NSApp sendEvent:ev];
            continue;
          }
          if (isPress && ![window isKeyWindow]) {
            [NSApp activateIgnoringOtherApps:YES];
            [window makeKeyAndOrderFront:nil];
          }

          switch (ev.type) {
            case NSEventTypeLeftMouseDown: {
              int hit = hud.hitTest(mx, my);
              if (hit >= 0) { pressedBtnId = hit; draggingCamera = false; aimingSlingshot = false; uiDirty = true; }
              else if (activeTool == SandboxTool::ClickSupernova) {
                detonateSupernovaAt(unprojectScreenToPlaneZ(mx, my, fboW, fboH, invViewProj, camEye, hubPos.z), true);
                paused = false;
              } else if (activeTool == SandboxTool::SlingBlackHole || activeTool == SandboxTool::SlingPulsar) {
                aimingSlingshot = true; aimingWeapon = activeTool;
                slingSpawn3D = slingTarget3D = unprojectScreenToPlaneZ(mx, my, fboW, fboH, invViewProj, camEye, hubPos.z);
              } else {
                draggingCamera = true; lastMouseX = mx; lastMouseY = my;
                if (autoSpin) { autoSpin = false; uiDirty = true; }
              }
              break;
            }
            case NSEventTypeRightMouseDown: {
              if (activeTool == SandboxTool::OrbitCam) {
                aimingSlingshot = true; aimingWeapon = SandboxTool::SlingBlackHole;
                slingSpawn3D = slingTarget3D = unprojectScreenToPlaneZ(mx, my, fboW, fboH, invViewProj, camEye, hubPos.z);
              } else {
                draggingCamera = true; lastMouseX = mx; lastMouseY = my;
                if (autoSpin) { autoSpin = false; uiDirty = true; }
              }
              break;
            }
            case NSEventTypeLeftMouseUp:
            case NSEventTypeRightMouseUp: {
              if (ev.type == NSEventTypeLeftMouseUp && pressedBtnId >= 0) {
                int relHit = hud.hitTest(mx, my);
                int fire = (relHit == pressedBtnId) ? pressedBtnId : -1;
                pressedBtnId = -1; uiDirty = true;
                if (fire >= 0) triggerUiAction(fire);
              }
              if (aimingSlingshot) {
                aimingSlingshot = false;
                Vec3f dv{(slingTarget3D.x - slingSpawn3D.x) * 0.24f, (slingTarget3D.y - slingSpawn3D.y) * 0.24f, 0.0f};
                if (std::hypot(dv.x, dv.y) < 4.0f) {
                  float rx = hubPos.x - slingSpawn3D.x, ry = hubPos.y - slingSpawn3D.y;
                  float rl = std::max(10.0f, std::hypot(rx, ry));
                  dv.x = (rx/rl)*28.0f - (ry/rl)*18.0f; dv.y = (ry/rl)*28.0f + (rx/rl)*18.0f;
                }
                launchRogueObject(slingSpawn3D, dv, aimingWeapon == SandboxTool::SlingBlackHole);
                paused = false;
              }
              draggingCamera = false;
              break;
            }
            case NSEventTypeLeftMouseDragged:
            case NSEventTypeRightMouseDragged:
            case NSEventTypeMouseMoved: {
              if (draggingCamera) {
                camYaw -= static_cast<float>(mx - lastMouseX) * 0.0065f;
                camPitch = std::clamp(camPitch + static_cast<float>(my - lastMouseY) * 0.0055f, -1.30f, 1.45f);
                lastMouseX = mx; lastMouseY = my;
              } else if (aimingSlingshot) {
                slingTarget3D = unprojectScreenToPlaneZ(mx, my, fboW, fboH, invViewProj, camEye, hubPos.z);
              } else {
                int nh = hud.hitTest(mx, my);
                if (nh != hoverBtnId) { hoverBtnId = nh; uiDirty = true; }
              }
              break;
            }
            case NSEventTypeScrollWheel: {
              float dy = static_cast<float>([ev scrollingDeltaY]);
              camDist = std::clamp(camDist * std::exp(-dy * 0.008f), 115.0f, 2800.0f);
              break;
            }
            case NSEventTypeKeyDown: {
              NSString* chars = [ev charactersIgnoringModifiers];
              if (chars.length > 0) {
                unichar c = [chars characterAtIndex:0];
                if (c == 27 || c == 'q' || c == 'Q') running = false;
                else if (c == ' ') { paused = !paused; uiDirty = true; }
                else [NSApp sendEvent:ev];
              }
              break;
            }
            default:
              [NSApp sendEvent:ev];
              break;
          }
        }

        if (!running || windowClosed) break;
        if (isHidden()) { // Minimised or hidden: draw nothing and let time stand still
          pressedBtnId = hoverBtnId = -1;
          draggingCamera = aimingSlingshot = false;
          uiDirty = true;
          tPrev = tFpsStart = std::chrono::steady_clock::now();
          fpsFrames = 0;
          continue;
        }

        int curW = std::max(320, static_cast<int>(view.bounds.size.width));
        int curH = std::max(240, static_cast<int>(view.bounds.size.height));
        ensureTargets(curW, curH, useRetina ? static_cast<float>([window backingScaleFactor]) : 1.0f);

        auto tNow = std::chrono::steady_clock::now();
        float rawDt = std::clamp(std::chrono::duration<float>(tNow - tPrev).count(), 0.0005f, 0.033f);
        tPrev = tNow;

        const BlackwellPreset& curPreset = presets[presetIdx];
        float physDt = static_cast<float>(rawDt * 6.0 * curPreset.timeScale * simSpeedMul);

        if (!paused) {
          if (autoSpin) camYaw += rawDt * 0.11f;
          simTime += physDt;
          for (int s = 0; s < 8; ++s) {
            stepYoshida4_3D(bodies, physDt / 8.0, 1.0, curPreset.softening);
            if (curPreset.dualGalaxyCollision) applyCoreDynamicalFriction(bodies, physDt / 8.0);
          }
          Vec3f mergedPos;
          while (mergeOneBlackHolePair(bodies, curPreset.dualGalaxyCollision, mergedPos)) {
            detonateSupernovaAt(mergedPos, false);
            uiDirty = true;
          }

          updateOrbitChimes(bodies, simTime, rawDt,
                            [&](float hz, float pan, float velocity) { synth.triggerPluck(hz, pan, velocity); });
          for (auto& b : bodies) {
            b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
            if (b.trail.size() > 200) b.trail.pop_front();
          }
        }

        // Write body buffer directly into Unified Memory!
        int bCount = std::min<int>(static_cast<int>(bodies.size()), kMaxBodies);
        float* bPtr = static_cast<float*>([bufBodies contents]);
        hubPos = {0, 0, 0};
        double totM = 0.0;
        for (int i = 0; i < bCount; ++i) {
          const auto& b = bodies[i];
          if (!b.isRogue) {
            totM += b.mass;
            hubPos.x += static_cast<float>(b.mass * b.px);
            hubPos.y += static_cast<float>(b.mass * b.py);
            hubPos.z += static_cast<float>(b.mass * b.pz);
          }
          const float* col = kPalette[b.colorIndex % 6];
          float bType = b.isBlackHole ? 1.0f : (b.isPulsar ? 2.0f : (b.kind == 0 ? 0.0f : 3.0f));
          size_t base = static_cast<size_t>(i) * kGpuBodyFloats;
          bPtr[base+0]=(float)b.px; bPtr[base+1]=(float)b.py; bPtr[base+2]=(float)b.pz; bPtr[base+3]=(float)b.mass;
          bPtr[base+4]=col[0]*(1+b.pulseGlow*0.8f); bPtr[base+5]=col[1]*(1+b.pulseGlow*0.8f);
          bPtr[base+6]=col[2]*(1+b.pulseGlow*0.8f); bPtr[base+7]=b.radius;
          bPtr[base+8]=(float)b.vx; bPtr[base+9]=(float)b.vy; bPtr[base+10]=(float)b.vz; bPtr[base+11]=bType;
          bPtr[base+12]=b.spinAxis.x; bPtr[base+13]=b.spinAxis.y; bPtr[base+14]=b.spinAxis.z; bPtr[base+15]=b.kerrSpin;
        }
        if (totM > 0.0) { hubPos.x /= (float)totM; hubPos.y /= (float)totM; hubPos.z /= (float)totM; }

        id<CAMetalDrawable> drawable = [view.metalLayer nextDrawable];
        if (!drawable) continue;

        id<MTLCommandBuffer> cmd = [queue commandBuffer];

        // 1. METAL 3 COMPUTE PIPELINE (Self-Gravity + Gas Shocks + 1M Relativistic Particles)
        constexpr float kDomainSize = 1280.0f;
        constexpr float kCellSize = kDomainSize / kGridDim;
        constexpr float kInvCellSize = 1.0f / kCellSize;
        float ptScale = (activeParticles >= 1000000) ? 760.0f : (activeParticles >= 500000 ? 940.0f : 1180.0f);
        float densityGain = std::clamp(std::sqrt(240000.0f / static_cast<float>(activeParticles)), 0.38f, 1.15f);

        SimParamsMtl simP{};
        simP.gridOriginInvH[0] = hubPos.x - 640.0f; simP.gridOriginInvH[1] = hubPos.y - 640.0f;
        simP.gridOriginInvH[2] = hubPos.z - 640.0f; simP.gridOriginInvH[3] = kInvCellSize;
        simP.hubAndDt[0] = hubPos.x; simP.hubAndDt[1] = hubPos.y; simP.hubAndDt[2] = hubPos.z; simP.hubAndDt[3] = physDt;
        simP.counts[0] = activeParticles; simP.counts[1] = static_cast<uint32_t>(bCount);
        simP.counts[2] = enableSelfGravity ? 1u : 0u; simP.counts[3] = enableSphShocks ? 1u : 0u;
        simP.scales[0] = (6800.0f * curPreset.selfGravityStrength) / std::max<uint32_t>(32768, activeParticles);
        simP.scales[1] = curPreset.sphPressureStrength;
        simP.scales[2] = std::max(4.0f, static_cast<float>(activeParticles) / 14000.0f);
        simP.scales[3] = static_cast<float>(simTime);
        simP.extra[0] = static_cast<float>(curPreset.softening * curPreset.softening + 4.0);
        simP.extra[1] = kCellSize; simP.extra[2] = ptScale; simP.extra[3] = densityGain;
        simP.display[0] = displayScale;

        if (!paused) {
          id<MTLComputeCommandEncoder> ce = [cmd computeCommandEncoder];
          auto disp = [&](uint32_t count) {
            [ce dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          };

          if (enableSelfGravity || enableSphShocks) {
            uint32_t totalInts = kGridVoxels * 4;
            [ce setComputePipelineState:psoClear];
            [ce setBuffer:bufGridAccum offset:0 atIndex:0];
            [ce setBytes:&totalInts length:sizeof(totalInts) atIndex:1];
            disp(totalInts);

            [ce setComputePipelineState:psoDeposit];
            [ce setBuffer:bufPos offset:0 atIndex:0];
            [ce setBuffer:bufVel offset:0 atIndex:1];
            [ce setBuffer:bufGridAccum offset:0 atIndex:2];
            [ce setBytes:&simP length:sizeof(simP) atIndex:3];
            disp(activeParticles);

            [ce setComputePipelineState:psoFluidL0];
            [ce setBuffer:bufGridAccum offset:0 atIndex:0];
            [ce setBuffer:bufGridFluid offset:0 atIndex:1];
            [ce setBuffer:bufRhoPyr offset:0 atIndex:2];
            [ce setBytes:&simP length:sizeof(simP) atIndex:3];
            disp(kGridVoxels);
          }

          if (enableSelfGravity) {
            auto restrictLvl = [&](uint32_t dDim, uint32_t sOff, uint32_t dOff) {
              LevelParamsMtl lp{{dDim, sOff, dOff, dDim*dDim*dDim}, {kDomainSize / dDim, 0, 0, 0}};
              [ce setComputePipelineState:psoRestrict];
              [ce setBuffer:bufRhoPyr offset:0 atIndex:0];
              [ce setBytes:&lp length:sizeof(lp) atIndex:1];
              disp(dDim * dDim * dDim);
            };
            restrictLvl(64, kOff128, kOff64);
            restrictLvl(32, kOff64,  kOff32);
            restrictLvl(16, kOff32,  kOff16);

            LevelParamsMtl lp16{{16, kOff16, 0, 4096}, {kDomainSize / 16.0f, 0, 0, 0}};
            [ce setComputePipelineState:psoCoarse16];
            [ce setBuffer:bufRhoPyr offset:0 atIndex:0];
            [ce setBuffer:bufPhiA offset:0 atIndex:1];
            [ce setBytes:&lp16 length:sizeof(lp16) atIndex:2];
            disp(4096);

            auto solveFine = [&](uint32_t fDim, uint32_t rOff) {
              uint32_t cnt = fDim * fDim * fDim;
              LevelParamsMtl lp{{fDim, rOff, 0, cnt}, {kDomainSize / fDim, 0, 0, 0}};
              [ce setComputePipelineState:psoProlong];
              [ce setBuffer:bufPhiA offset:0 atIndex:0];
              [ce setBuffer:bufPhiB offset:0 atIndex:1];
              [ce setBytes:&lp length:sizeof(lp) atIndex:2];
              disp(cnt);

              [ce setComputePipelineState:psoJacobi];
              [ce setBuffer:bufRhoPyr offset:0 atIndex:0];
              [ce setBytes:&lp length:sizeof(lp) atIndex:3];
              for (int it = 0; it < poissonSweeps(fDim); ++it) {
                bool even = (it % 2 == 0);
                [ce setBuffer:(even ? bufPhiB : bufPhiA) offset:0 atIndex:1];
                [ce setBuffer:(even ? bufPhiA : bufPhiB) offset:0 atIndex:2];
                disp(cnt);
              }
            };
            solveFine(32,  kOff32);
            solveFine(64,  kOff64);
            solveFine(128, kOff128);
          }

          // Sweep live supernova fronts through the swarm before the particle step
          for (auto& ring : blastRings) {
            float r0 = ring.radius;
            float growth = ring.advance(physDt);
            BlastParamsMtl bl{{ring.center.x, ring.center.y, ring.center.z, r0},
                              {growth, static_cast<float>(activeParticles), 0, 0}};
            [ce setComputePipelineState:psoSupernova];
            [ce setBuffer:bufPos offset:0 atIndex:0];
            [ce setBuffer:bufVel offset:0 atIndex:1];
            [ce setBytes:&bl length:sizeof(bl) atIndex:2];
            disp(activeParticles);
          }
          blastRings.erase(std::remove_if(blastRings.begin(), blastRings.end(),
                                          [](const SupernovaRing& r) { return r.finished(); }),
                           blastRings.end());

          [ce setComputePipelineState:psoStep];
          [ce setBuffer:bufPos offset:0 atIndex:0];
          [ce setBuffer:bufVel offset:0 atIndex:1];
          [ce setBuffer:bufBodies offset:0 atIndex:2];
          [ce setBuffer:bufGridFluid offset:0 atIndex:3];
          [ce setBuffer:bufPhiA offset:0 atIndex:4];
          [ce setBytes:&simP length:sizeof(simP) atIndex:5];
          disp(activeParticles);
          [ce endEncoding];
        }

        // Build Camera & Ribbons
        float cp = std::cos(camPitch), sp = std::sin(camPitch), cy = std::cos(camYaw), sy = std::sin(camYaw);
        camEye = {hubPos.x + sy*cp*camDist, hubPos.y - cy*cp*camDist, hubPos.z + sp*camDist};
        Vec3f upHint = (std::abs(camPitch) > 1.36f)
                           ? Vec3f{-sy*(camPitch>0?1.f:-1.f), cy*(camPitch>0?1.f:-1.f), 0.15f}
                           : Vec3f{0,0,1};
        Mat4 viewM = mat4LookAt(camEye, hubPos, upHint);
        Mat4 projM = mat4PerspectiveMetal(46.0f * 3.14159265f / 180.0f, static_cast<float>(fboW) / fboH, 4.0f, 9500.0f);
        Mat4 viewProj = mat4Mul(projM, viewM);
        invViewProj = mat4Invert(viewProj);

        CameraUniformsMtl camU{};
        std::memcpy(camU.viewProj, viewProj.m, 64);
        std::memcpy(camU.invViewProj, invViewProj.m, 64);
        camU.camEyeTime[0]=camEye.x; camU.camEyeTime[1]=camEye.y; camU.camEyeTime[2]=camEye.z; camU.camEyeTime[3]=(float)simTime;
        camU.hubBodyCount[0]=hubPos.x; camU.hubBodyCount[1]=hubPos.y; camU.hubBodyCount[2]=hubPos.z; camU.hubBodyCount[3]=(float)bCount;
        camU.viewportOpts[0]=(float)fboW; camU.viewportOpts[1]=(float)fboH;
        camU.viewportOpts[2]=showGrid?1.f:0.f; camU.viewportOpts[3]=(float)kerrMode;

        uint32_t ribbonCount = 0;
        float* rPtr = static_cast<float*>([bufRibbons contents]);
        auto pushRibbon = [&](Vec3f p0, Vec3f p1, float r, float g, float b, float a, float hw, float boost) {
          if (ribbonCount >= kMaxRibbons) return;
          size_t base = static_cast<size_t>(ribbonCount++) * kRibbonFloats;
          rPtr[base+0]=p0.x; rPtr[base+1]=p0.y; rPtr[base+2]=p0.z; rPtr[base+3]=hw;
          rPtr[base+4]=p1.x; rPtr[base+5]=p1.y; rPtr[base+6]=p1.z; rPtr[base+7]=boost;
          rPtr[base+8]=r; rPtr[base+9]=g; rPtr[base+10]=b; rPtr[base+11]=a;
        };

        for (int s = 0; s < 4; ++s) {
          float a = -1.5707963f + s * 1.5707963f;
          pushRibbon({hubPos.x + std::cos(a)*26.f, hubPos.y + std::sin(a)*26.f, hubPos.z},
                     {hubPos.x + std::cos(a)*440.f, hubPos.y + std::sin(a)*440.f, hubPos.z},
                     0.50f, 0.62f, 1.0f, 0.36f, 1.6f, 1.2f);
        }
        for (int i = 0; i < bCount; ++i) {
          const auto& b = bodies[i];
          const float* col = kPalette[b.colorIndex % 6];
          for (size_t k = 1; k < b.trail.size(); ++k) {
            float t = static_cast<float>(k) / b.trail.size();
            pushRibbon(b.trail[k-1], b.trail[k], col[0], col[1], col[2], 0.14f + t*t*0.95f, 1.3f + t*1.8f, 1.5f);
          }
          if (b.isPulsar) {
            float sa = (float)simTime * 4.8f + i * 1.7f;
            Vec3f bd{std::cos(sa)*0.55f, std::sin(sa)*0.55f, 0.835f}, c{(float)b.px, (float)b.py, (float)b.pz};
            pushRibbon(c, {c.x+bd.x*185.f, c.y+bd.y*185.f, c.z+bd.z*185.f}, 0.35f, 0.95f, 1.0f, 0.85f, 2.8f, 2.4f);
            pushRibbon(c, {c.x-bd.x*185.f, c.y-bd.y*185.f, c.z-bd.z*185.f}, 0.35f, 0.95f, 1.0f, 0.85f, 2.8f, 2.4f);
          }
        }
        for (const auto& ring : blastRings) {
          float fade = std::clamp(1.0f - ring.radius / ring.maxRadius, 0.0f, 1.0f);
          for (int s = 0; s < 40; ++s) {
            float a0 = s * 6.2831853f / 40.f, a1 = (s + 1) * 6.2831853f / 40.f;
            pushRibbon({ring.center.x + std::cos(a0)*ring.radius, ring.center.y + std::sin(a0)*ring.radius, ring.center.z},
                       {ring.center.x + std::cos(a1)*ring.radius, ring.center.y + std::sin(a1)*ring.radius, ring.center.z},
                       0.35f, 0.92f, 1.0f, fade * 0.95f, 3.2f, 2.6f);
          }
        }
        if (aimingSlingshot) {
          bool isBh = (aimingWeapon == SandboxTool::SlingBlackHole);
          float cr = isBh ? 1.0f : 0.30f, cg = isBh ? 0.65f : 0.96f, cb = isBh ? 0.18f : 1.0f;
          pushRibbon(slingSpawn3D, slingTarget3D, 1.0f, 0.95f, 0.85f, 0.85f, 2.0f, 1.8f);
          Vec3f simP2 = slingSpawn3D, simV2{(slingTarget3D.x - slingSpawn3D.x)*0.24f, (slingTarget3D.y - slingSpawn3D.y)*0.24f, 0.0f};
          for (int step = 0; step < 48; ++step) {
            Vec3f acc{0,0,0};
            for (int i = 0; i < bCount; ++i) {
              float dx = (float)bodies[i].px - simP2.x, dy = (float)bodies[i].py - simP2.y, dz = (float)bodies[i].pz - simP2.z;
              float invR = 1.0f / std::sqrt(dx*dx + dy*dy + dz*dz + 36.0f);
              float s = (float)bodies[i].mass * invR * invR * invR;
              acc.x += dx*s; acc.y += dy*s; acc.z += dz*s;
            }
            simV2.x += acc.x*0.22f; simV2.y += acc.y*0.22f; simV2.z += acc.z*0.22f;
            Vec3f np{simP2.x + simV2.x*0.22f, simP2.y + simV2.y*0.22f, simP2.z + simV2.z*0.22f};
            float fd = 1.0f - step / 48.0f;
            pushRibbon(simP2, np, cr, cg, cb, fd*0.92f, 2.4f*fd + 1.0f, 2.2f);
            simP2 = np;
          }
        }

        // 2. RAY-TRACED BACKGROUND at one pixel per point (the most expensive shader), then the HDR SCENE PASS
        MTLRenderPassDescriptor* bgPass = [MTLRenderPassDescriptor renderPassDescriptor];
        bgPass.colorAttachments[0].texture = texBg;
        bgPass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        bgPass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> bgEnc = [cmd renderCommandEncoderWithDescriptor:bgPass];
        [bgEnc setRenderPipelineState:rpsoBg];
        [bgEnc setFragmentBytes:&camU length:sizeof(camU) atIndex:0];
        [bgEnc setFragmentBuffer:bufBodies offset:0 atIndex:1];
        [bgEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [bgEnc endEncoding];

        MTLRenderPassDescriptor* hdrPass = [MTLRenderPassDescriptor renderPassDescriptor];
        hdrPass.colorAttachments[0].texture = texHdr;
        hdrPass.colorAttachments[0].loadAction = MTLLoadActionClear;
        hdrPass.colorAttachments[0].storeAction = MTLStoreActionStore;
        hdrPass.colorAttachments[0].clearColor = MTLClearColorMake(0.003, 0.005, 0.015, 1.0);
        hdrPass.depthAttachment.texture = texDepth;
        hdrPass.depthAttachment.loadAction = MTLLoadActionClear;
        hdrPass.depthAttachment.storeAction = MTLStoreActionDontCare;
        hdrPass.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> re = [cmd renderCommandEncoderWithDescriptor:hdrPass];
        [re setRenderPipelineState:rpsoCopy];
        [re setDepthStencilState:depthOffState];
        [re setFragmentTexture:texBg atIndex:0];
        [re setFragmentSamplerState:linSampler atIndex:0];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        if (bCount > 0) {
          [re setRenderPipelineState:rpsoSphere];
          [re setDepthStencilState:depthWriteState];
          [re setVertexBuffer:bufSphereV offset:0 atIndex:0];
          [re setVertexBytes:&camU length:sizeof(camU) atIndex:1];
          [re setVertexBuffer:bufBodies offset:0 atIndex:2];
          [re setFragmentBytes:&camU length:sizeof(camU) atIndex:0];
          [re setFragmentBuffer:bufBodies offset:0 atIndex:1];
          [re drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                         indexCount:sphereIdx.size()
                          indexType:MTLIndexTypeUInt32
                        indexBuffer:bufSphereI
                  indexBufferOffset:0
                      instanceCount:bCount];
        }

        [re setRenderPipelineState:rpsoParticles];
        [re setDepthStencilState:depthReadState];
        [re setVertexBuffer:bufPos offset:0 atIndex:0];
        [re setVertexBuffer:bufVel offset:0 atIndex:1];
        [re setVertexBytes:&camU length:sizeof(camU) atIndex:2];
        [re setVertexBytes:&simP length:sizeof(simP) atIndex:3];
        [re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:activeParticles];

        if (ribbonCount > 0) {
          [re setRenderPipelineState:rpsoRibbon];
          [re setVertexBuffer:bufRibbons offset:0 atIndex:0];
          [re setVertexBytes:&camU length:sizeof(camU) atIndex:1];
          [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:ribbonCount];
        }
        [re endEncoding];

        // 3. SEPARABLE RGBA16FLOAT BLOOM
        if (showBloom) {
          // Blur steps are based on points, so the glow keeps its size on Retina displays
          int bh = std::max(32, fboH / 2);
          MTLRenderPassDescriptor* bpA = [MTLRenderPassDescriptor renderPassDescriptor];
          bpA.colorAttachments[0].texture = texBloomA;
          bpA.colorAttachments[0].loadAction = MTLLoadActionDontCare;
          bpA.colorAttachments[0].storeAction = MTLStoreActionStore;
          id<MTLRenderCommandEncoder> beA = [cmd renderCommandEncoderWithDescriptor:bpA];
          camU.postOpts[0] = 1.35f / fboW; camU.postOpts[1] = 0.0f; camU.postOpts[2] = 1.0f;
          [beA setRenderPipelineState:rpsoBloom];
          [beA setFragmentTexture:texHdr atIndex:0];
          [beA setFragmentSamplerState:linSampler atIndex:0];
          [beA setFragmentBytes:&camU length:sizeof(camU) atIndex:0];
          [beA drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          [beA endEncoding];

          MTLRenderPassDescriptor* bpB = [MTLRenderPassDescriptor renderPassDescriptor];
          bpB.colorAttachments[0].texture = texBloomB;
          bpB.colorAttachments[0].loadAction = MTLLoadActionDontCare;
          bpB.colorAttachments[0].storeAction = MTLStoreActionStore;
          id<MTLRenderCommandEncoder> beB = [cmd renderCommandEncoderWithDescriptor:bpB];
          camU.postOpts[0] = 0.0f; camU.postOpts[1] = 1.35f / bh; camU.postOpts[2] = 0.0f;
          [beB setRenderPipelineState:rpsoBloom];
          [beB setFragmentTexture:texBloomA atIndex:0];
          [beB setFragmentSamplerState:linSampler atIndex:0];
          [beB setFragmentBytes:&camU length:sizeof(camU) atIndex:0];
          [beB drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          [beB endEncoding];
        }

        // 4. UPDATE INTERACTIVE STUDIO UI OVERLAY (Shared Unified Memory Texture!)
        fpsFrames++;
        float fpsElapsed = std::chrono::duration<float>(tNow - tFpsStart).count();
        if (fpsElapsed >= 0.35f) {
          displayFps = fpsFrames / fpsElapsed;
          displayMs = 1000.0f / std::max(1.0f, displayFps);
          fpsFrames = 0; tFpsStart = tNow;
          if (showHud) uiDirty = true;
        }

        if (uiDirty || renderedFrames == 0) {
          uiDirty = false;
          hud.beginFrame();

          if (!showHud) {
            hud.addButton(BTN_TOGGLE_HUD, 14, 14, 196, 34, "SHOW CONTROLS", UiBtnStyle::ActiveGold, hoverBtnId, pressedBtnId, 2);
          } else {
            const int tlX = 14, tlY = 14, tlW = 564, tlH = 146;
            hud.drawPanel(tlX, tlY, tlW, tlH, 8);
            hud.drawText(tlX + 16, tlY + 14, "BLACKWELL COSMOS v2.0 - METAL 3", 192, 206, 255, 2);
            hud.addButton(BTN_TOGGLE_HUD, tlX + tlW - 120, tlY + 8, 106, 28, "HIDE UI", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
            hud.drawText(tlX + 16, tlY + 44, "GPU: " + gpuName.substr(0, 39), 93, 224, 164, 2);

            char l3[128], l4[128];
            std::snprintf(l3, sizeof(l3), "FPS: %.0f (%.2f MS) | SWARM: %s", displayFps, displayMs, formatWithCommas(activeParticles).c_str());
            hud.drawText(tlX + 16, tlY + 68, l3, 255, 214, 104, 2);

            uint64_t allocMiB = [device currentAllocatedSize] / (1024 * 1024);
            std::snprintf(l4, sizeof(l4), "UNIFIED VRAM: %llu / %llu MB | AUDIO: COREAUDIO",
                          static_cast<unsigned long long>(allocMiB), static_cast<unsigned long long>(unifiedMaxMiB));
            hud.drawText(tlX + 16, tlY + 92, l4, 158, 206, 255, 2);
            hud.drawText(tlX + 16, tlY + 120, "LEFT-DRAG ORBITS 3D CAMERA  |  RIGHT-DRAG OR USE SANDBOX BAR TO SLING BLACK HOLES!", 255, 214, 130, 1);

            const int nPresets = std::min<int>(8, static_cast<int>(presets.size()));
            const int trW = 508, trH = 48 + nPresets * 34 + 44;
            const int trX = std::max(tlX + tlW + 16, hud.width - trW - 14), trY = 14;
            if (trX + trW <= hud.width) {
              hud.drawPanel(trX, trY, trW, trH, 8);
              hud.drawText(trX + 16, trY + 16, "ASTROPHYSICAL WORLDS", 192, 206, 255, 2);
              for (int i = 0; i < nPresets; ++i) {
                bool isCur = (i == presetIdx);
                std::string t = presets[i].title.substr(0, std::min<size_t>(33, presets[i].title.size()));
                hud.addButton(BTN_PRESET_BASE + i, trX + 14, trY + 42 + i * 34, trW - 28, 30,
                              (isCur ? "> " : "  ") + std::to_string(i + 1) + ". " + t,
                              isCur ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2, true);
              }
              int uy = trY + 46 + nPresets * 34;
              hud.addButton(BTN_ZOOM_IN,  trX + 14,  uy, 114, 32, "ZOOM +",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_ZOOM_OUT, trX + 136, uy, 114, 32, "ZOOM -",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_RESEED,   trX + 258, uy, 114, 32, "RE-SEED", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_RECENTER, trX + 380, uy, 114, 32, "CENTER",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
            }

            const int dockW = std::min(hud.width - 20, 1200), dockH = 138;
            const int dockX = std::max(10, (hud.width - dockW) / 2), dockY = std::max(300, hud.height - dockH - 12);
            if (dockW >= 900 && dockY + dockH <= hud.height) {
              hud.drawPanel(dockX, dockY, dockW, dockH, 10);
              int ry1 = dockY + 10;
              hud.drawText(dockX + 16, ry1 + 10, "SANDBOX:", 255, 212, 118, 2);
              hud.addButton(BTN_TOOL_ORBIT, dockX + 122, ry1, 136, 34, "ORBIT CAM", activeTool==SandboxTool::OrbitCam?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_TOOL_BH, dockX + 266, ry1, 142, 34, "+SLING BH", activeTool==SandboxTool::SlingBlackHole?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_TOOL_PULSAR, dockX + 416, ry1, 124, 34, "+PULSAR", activeTool==SandboxTool::SlingPulsar?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_TOOL_NOVA, dockX + 548, ry1, 152, 34, "+SUPERNOVA", activeTool==SandboxTool::ClickSupernova?UiBtnStyle::Danger:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_FIRE_RANDOM_BH, dockX + 716, ry1, 152, 34, "! FIRE BH", UiBtnStyle::WarningAmber, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_BOOM_NOVA, dockX + 876, ry1, 146, 34, "* DETONATE", UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_CLEAR_ROGUES, dockX + 1030, ry1, 154, 34, "CLEAR ROGUES", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);

              int ry2 = dockY + 52;
              hud.addButton(BTN_PLAY_PAUSE, dockX + 16, ry2, 134, 34, paused ? "> RESUME" : "|| PAUSE", paused ? UiBtnStyle::WarningAmber : UiBtnStyle::ActiveEmerald, hoverBtnId, pressedBtnId, 2);
              hud.drawText(dockX + 168, ry2 + 10, "SPEED:", 172, 186, 232, 2);
              const int spIds[4] = {BTN_SPEED_05, BTN_SPEED_10, BTN_SPEED_20, BTN_SPEED_40};
              const float spVals[4] = {0.5f, 1.0f, 2.0f, 4.0f};
              const char* spLbls[4] = {"0.5X", "1.0X", "2.0X", "4.0X"};
              for (int i = 0; i < 4; ++i)
                hud.addButton(spIds[i], dockX + 248 + i*76, ry2, 70, 34, spLbls[i], std::abs(simSpeedMul - spVals[i]) < 0.05f ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);

              hud.drawText(dockX + 572, ry2 + 10, "PARTICLES:", 172, 186, 232, 2);
              const int ptIds[4] = {BTN_PART_131K, BTN_PART_262K, BTN_PART_524K, BTN_PART_1M};
              const uint32_t ptCnts[4] = {131072, 262144, 524288, 1048576};
              const int ptWs[4] = {108, 108, 108, 126};
              const char* ptLbls[4] = {"131K", "262K", "524K", "1.05M"};
              int px = dockX + 706;
              for (int i = 0; i < 4; ++i) {
                hud.addButton(ptIds[i], px, ry2, ptWs[i], 34, ptLbls[i], activeParticles == ptCnts[i] ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
                px += ptWs[i] + 9;
              }

              int ry3 = dockY + 94, rx = dockX + 16;
              auto nx = [&](int w) { int cur = rx; rx += w + 8; return cur; };
              hud.addButton(BTN_SELF_GRAV, nx(160), ry3, 160, 34, enableSelfGravity ? "SELF-GRAV:ON" : "SELF-GRAV:OFF", enableSelfGravity ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_SPH_SHOCK, nx(160), ry3, 160, 34, enableSphShocks ? "GAS SHOCK:ON" : "GAS SHOCK:OFF", enableSphShocks ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_KERR_MODE, nx(138), ry3, 138, 34, kerrMode==2?"KERR:ULTRA":(kerrMode==1?"KERR:ON":"KERR:OFF"), kerrMode==2?UiBtnStyle::ActiveGold:(kerrMode==1?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral), hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_AUTO_ORBIT, nx(114), ry3, 114, 34, autoSpin ? "SPIN:ON" : "SPIN:OFF", autoSpin ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_SPACETIME, nx(102), ry3, 102, 34, showGrid ? "GRID:ON" : "GRID:OFF", showGrid ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_BLOOM, nx(114), ry3, 114, 34, showBloom ? "BLOOM:ON" : "BLOOM:OFF", showBloom ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_AUDIO, nx(114), ry3, 114, 34, synth.isMuted() ? "AUDIO:OFF" : "AUDIO:ON", synth.isMuted() ? UiBtnStyle::Neutral : UiBtnStyle::ActiveEmerald, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_VSYNC, nx(126), ry3, 126, 34, vsyncEnabled ? "VSYNC:ON" : "VSYNC:MAX", vsyncEnabled ? UiBtnStyle::Neutral : UiBtnStyle::ActiveGold, hoverBtnId, pressedBtnId, 2);
              hud.addButton(BTN_QUIT, nx(76), ry3, 76, 34, "QUIT", UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);
            }
          }
          [texHud replaceRegion:MTLRegionMake2D(0, 0, hud.width, hud.height)
                    mipmapLevel:0
                      withBytes:hud.rgba.data()
                    bytesPerRow:static_cast<NSUInteger>(hud.width * 4)];
        }

        // 5. ACES FILMIC COMPOSITE + STUDIO UI OVERLAY -> CAMetalDrawable
        MTLRenderPassDescriptor* compPass = [MTLRenderPassDescriptor renderPassDescriptor];
        compPass.colorAttachments[0].texture = drawable.texture;
        compPass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        compPass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> ceComp = [cmd renderCommandEncoderWithDescriptor:compPass];
        camU.postOpts[2] = showBloom ? 0.94f : 0.0f;
        camU.postOpts[3] = 1.08f;
        [ceComp setRenderPipelineState:rpsoComposite];
        [ceComp setFragmentTexture:texHdr atIndex:0];
        [ceComp setFragmentTexture:(texBloomB ? texBloomB : texHdr) atIndex:1];
        [ceComp setFragmentSamplerState:linSampler atIndex:0];
        [ceComp setFragmentBytes:&camU length:sizeof(camU) atIndex:0];
        [ceComp drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

        [ceComp setRenderPipelineState:rpsoHud];
        [ceComp setFragmentTexture:texHud atIndex:0];
        [ceComp setFragmentSamplerState:nearSampler atIndex:0];
        [ceComp drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [ceComp endEncoding];

        [cmd presentDrawable:drawable];
        [cmd commit];
        lastCmd = cmd;
        renderedFrames++;
      }
    }

    [[NSNotificationCenter defaultCenter] removeObserver:closeObserver];
    finishLastFrame();
    synth.stop();
  }
  return 0;
}

