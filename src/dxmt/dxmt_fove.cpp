#include "dxmt_fove.hpp"
#include "airconv_public.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace dxmt {

#define FOVE_LOG(...) fprintf(stderr, "[fove] " __VA_ARGS__)

static int
fove_level_from_env() {
  const char *s = getenv("DXMT_FOVE");
  if (!s || !*s || !strcmp(s, "off") || !strcmp(s, "0"))
    return 0;
  if (!strcmp(s, "low"))
    return 1;
  if (!strcmp(s, "medium"))
    return 2;
  return 3; // high, 1, anything else
}

static float
env_float(const char *name, float dflt) {
  const char *s = getenv(name);
  return s && *s ? (float)atof(s) : dflt;
}

bool
Foveation::enabled() {
  static int level = fove_level_from_env();
  return level != 0;
}

bool
Foveation::tableDecoder() {
  static bool table = getenv("DXMT_FOVE_DECODER") && !strcmp(getenv("DXMT_FOVE_DECODER"), "table");
  return table;
}

Foveation &
Foveation::get() {
  static Foveation instance;
  return instance;
}

void
Foveation::setEye(uint32_t width, uint32_t height, const float *centres) {
  std::lock_guard<std::mutex> lock(mutex_);
  eye_w_ = width;
  eye_h_ = height;
  if (centres)
    for (int i = 0; i < 4; i++)
      centres_[i] = centres[i] > 0.f && centres[i] < 1.f ? centres[i] : 0.5f;
  gen_++;
}

// Klepton's profile (docs/FOVEATION.md §4.2): full rate in a box, a linear ramp, then the floor.
static float
profile(float d, float box, float ramp, float fl) {
  d = fabsf(d) - box * 0.5f;
  if (d <= 0)
    return 1.0f;
  if (ramp <= 0 || d >= ramp)
    return fl;
  return 1.0f - (1.0f - fl) * d / ramp;
}

static float
profile2(float x, const float c[2], float box, float ramp, float fl) {
  return fmaxf(profile(x - c[0], box, ramp, fl), profile(x - c[1], box, ramp, fl));
}

static obj_handle_t
make_buffer(WMT::Device device, const void *data, size_t size) {
  WMTBufferInfo info{};
  info.length = size;
  info.options = WMTResourceStorageModeShared;
  info.memory.set(nullptr);
  auto buffer = device.newBuffer(info);
  memcpy(info.memory.get(), data, size);
  obj_handle_t h = buffer.handle;
  buffer.retain(); // kept for the process
  return h;
}

static obj_handle_t
make_map(WMT::Device device, uint32_t W, uint32_t H, std::vector<float> &h, std::vector<float> &v, obj_handle_t *buffer,
         uint32_t *pw, uint32_t *ph, std::vector<float> *tables = nullptr) {
  WMTRateMapInfo info{};
  if (tables) {
    tables->assign(2 * (W + 1) + 2 * (H + 1), 0.0f);
    info.tables.set(tables->data());
  }
  info.screen_width = W;
  info.screen_height = H;
  info.h_count = h.size();
  info.v_count = v.size();
  info.h_curve.set(h.data());
  info.v_curve.set(v.data());
  MTLDevice_newRasterizationRateMap(device.handle, &info);
  *buffer = info.ret_buffer;
  if (pw)
    *pw = info.ret_physical_width;
  if (ph)
    *ph = info.ret_physical_height;
  return info.ret_map;
}

void
Foveation::init(WMT::Device device) {
  if (device_)
    return;
  device_ = device;
  level_ = fove_level_from_env();
  switch (level_) {
  case 1:
    box_ = 1216.f / 2016;
    floor_ = 1.f / 3;
    break;
  case 2:
    box_ = 1024.f / 2016;
    floor_ = 0.22f;
    break;
  default:
    box_ = 0.30f;
    floor_ = 0.08f;
    break;
  }
  ramp_ = 384.f / 2016;
  box_ = env_float("DXMT_FOVE_BOX", box_);
  ramp_ = env_float("DXMT_FOVE_RAMP", ramp_);
  floor_ = env_float("DXMT_FOVE_FLOOR", floor_);
  if (!(floor_ > 0.02f))
    floor_ = 0.02f;
  if (floor_ > 1)
    floor_ = 1;
  identity_ = getenv("DXMT_FOVE_IDENTITY") && atoi(getenv("DXMT_FOVE_IDENTITY"));
  if (const char *t = getenv("DXMT_FOVE_TRACE")) // seconds after start: log the pass decisions of one frame
    trace_at_ = atof(t);
  start_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();

  std::vector<float> one = {1.0f, 1.0f};
  std::vector<float> one_v = {1.0f, 1.0f};
  identity_map_ = make_map(device, 8192, 8192, one, one_v, &identity_buffer_, nullptr, nullptr);
  uint32_t zeros[64] = {};
  identity_table_ = make_buffer(device, zeros, sizeof zeros);
  if (!identity_map_) {
    FOVE_LOG("this device has no rasterization rate maps: foveation stays off (shaders still carry the remap)\n");
    failed_ = true;
    active_ = false;
  }

  if (const char *e = getenv("DXMT_FOVE_EYE")) {
    unsigned w = 0, h = 0;
    if (sscanf(e, "%ux%u", &w, &h) == 2) {
      float c[4] = {0.5f, 0.5f, 0.5f, 0.5f};
      if (const char *cs = getenv("DXMT_FOVE_CENTRES"))
        sscanf(cs, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]);
      setEye(w, h, c);
    }
  }
  FOVE_LOG("ON: level %d, box %.3f H, ramp %.3f H, floor %.3f%s; eye %ux%u%s\n", level_, box_, ramp_, floor_,
           identity_ ? " (IDENTITY map: mapping machinery on, rate 1.0 everywhere)" : "", eye_w_, eye_h_,
           eye_w_ ? "" : " (not set yet: DXMT_FOVE_EYE or dxmt_fove_set_eye)");
}

void
Foveation::buildMap() {
  uint32_t W, H;
  float c[4];
  {
    std::lock_guard<std::mutex> lock(mutex_);
    W = eye_w_;
    H = eye_h_;
    memcpy(c, centres_, sizeof c);
    built_gen_ = gen_;
  }
  if (!W || !H || failed_)
    return;
  int nh = std::min<int>(W / 16 + 1, 4096), nv = std::min<int>(H / 16 + 1, 4096);
  std::vector<float> hc(nh), vc(nv);
  float half = W * 0.5f;
  float box = box_ * H, ramp = ramp_ * H;
  // double-wide: each half peaks at its eye's straight-ahead point and (the envelope) where the other eye's
  // would be in it (Klepton FOVEATION.md 4.2: the outer side of each eye otherwise blurs); DXMT_FOVE_PER_EYE=1
  // keeps the single peak (fewer fragments)
  static bool per_eye = getenv("DXMT_FOVE_PER_EYE") && atoi(getenv("DXMT_FOVE_PER_EYE"));
  float e0[2] = {c[0] * half, (per_eye ? c[0] : c[2]) * half};
  float e1[2] = {half + c[2] * half, half + (per_eye ? c[2] : c[0]) * half};
  float cy = 0.5f * (c[1] + c[3]) * H;
  for (int k = 0; k < nh; k++) {
    float x = (float)k * (float)W / (float)(nh - 1);
    float a = profile2(x, e0, box, ramp, floor_), b = profile2(x, e1, box, ramp, floor_);
    hc[k] = identity_ ? 1.0f : x < half ? a : x > half ? b : fmaxf(a, b);
  }
  for (int k = 0; k < nv; k++) {
    float y = (float)k * (float)H / (float)(nv - 1);
    vc[k] = identity_ ? 1.0f : profile(y - cy, box, ramp, floor_);
  }
  uint32_t pw = 0, ph = 0;
  obj_handle_t buffer = 0;
  std::vector<float> tables;
  obj_handle_t map = make_map(device_, W, H, hc, vc, &buffer, &pw, &ph, &tables);
  if (!map) {
    FOVE_LOG("could not build a %ux%u rate map: foveation off\n", W, H);
    failed_ = true;
    active_ = false;
    return;
  }
  // a replaced map may still be referenced by command buffers in flight: keep it (rebuilds are rare)
  map_ = map;
  map_buffer_ = buffer;
  {
    // SM50_FOVE_TABLE_*: header, then s2p_x, s2p_y, p2s_x, p2s_y
    std::vector<uint32_t> t(SM50_FOVE_TABLE_HEADER + (W + 1) + (H + 1) + (pw + 1) + (ph + 1));
    t[0] = W;
    t[1] = H;
    t[2] = pw;
    t[3] = ph;
    size_t o = SM50_FOVE_TABLE_HEADER;
    memcpy(&t[o], &tables[0], 4 * (W + 1 + H + 1));
    o += W + 1 + H + 1;
    // winemetal packs p2s right after s2p: s2p_x[W+1] s2p_y[H+1] p2s_x[pw+1] p2s_y[ph+1]
    memcpy(&t[o], &tables[W + 1 + H + 1], 4 * (pw + 1 + ph + 1));
    table_buffer_ = make_buffer(device_, t.data(), t.size() * 4);
    if (getenv("DXMT_FOVE_DUMP_TABLES")) {
      for (uint32_t x = 0; x <= W; x += 256)
        FOVE_LOG("s2p x %u -> %.2f\n", x, tables[x]);
      for (uint32_t y = 0; y <= H; y += 256)
        FOVE_LOG("s2p y %u -> %.2f\n", y, tables[W + 1 + y]);
      for (uint32_t x = 0; x <= pw; x += 128)
        FOVE_LOG("p2s x %u -> %.2f\n", x, tables[W + 1 + H + 1 + x]);
    }
  }
  FOVE_LOG("map %ux%u -> physical %ux%u (%.1f%% of the fragments), centres %.3f,%.3f %.3f,%.3f\n", W, H, pw, ph,
           100.0 * pw * ph / ((double)W * H), c[0], c[1], c[2], c[3]);
}

bool
Foveation::isEye(uint32_t width, uint32_t height) {
  return width == eye_w_ && height == eye_h_ && width;
}

bool
Foveation::ready() {
  if (failed_)
    return false;
  if (built_gen_ != gen_)
    buildMap();
  return map_ != 0;
}

void
Foveation::refuse(const char *what) {
  stats.refused++;
  if (active_) {
    FOVE_LOG("REFUSED: %s -- foveation off for the rest of the run\n", what);
    active_ = false;
  }
}

WMT::Buffer
Foveation::mapBuffer() const {
  WMT::Buffer b;
  if (tableDecoder())
    b.handle = table_buffer_ ? table_buffer_ : identity_table_;
  else
    b.handle = map_buffer_ ? map_buffer_ : identity_buffer_;
  return b;
}

WMT::Buffer
Foveation::identityBuffer() const {
  WMT::Buffer b;
  b.handle = tableDecoder() ? identity_table_ : identity_buffer_;
  return b;
}

void
Foveation::frame(uint64_t frame_id) {
  if (frame_id != last_frame_) {
    last_frame_ = frame_id;
    stats.frames++;
  }
  double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  if (trace_at_ > 0 && !trace_frame && now - start_ >= trace_at_) {
    trace_frame = frame_id + 1;
    FOVE_LOG("tracing frame %llu\n", (unsigned long long)trace_frame);
  }
  if (last_report_ == 0) {
    last_report_ = now;
    return;
  }
  if (now - last_report_ < 10.0)
    return;
  auto d = [&](uint64_t FoveStats::*f) { return stats.*f - reported_.*f; };
  double frames = (double)std::max<uint64_t>(d(&FoveStats::frames), 1);
  FOVE_LOG("%s: %.1f fps; per frame: %.1f passes, %.1f mapped, %.1f physical SRV binds, %.2f copies; "
           "odd reads %llu, refused %llu (total)\n",
           active_ ? "on" : "OFF", frames / (now - last_report_), d(&FoveStats::passes) / frames,
           d(&FoveStats::mapped) / frames, d(&FoveStats::physical_binds) / frames, d(&FoveStats::copies) / frames,
           (unsigned long long)stats.odd_reads, (unsigned long long)stats.refused);
  reported_ = stats;
  last_report_ = now;
}

} // namespace dxmt

extern "C" void
dxmt_fove_set_eye(uint32_t width, uint32_t height, const float *centres) {
  dxmt::Foveation::get().setEye(width, height, centres);
}
