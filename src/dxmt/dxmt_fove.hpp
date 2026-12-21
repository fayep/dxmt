#pragma once

/*
 * Fixed foveated rendering (prototype, env-gated: DXMT_FOVE=off|low|medium|high, default off).
 *
 * Rule: coordinates are always SCREEN; a texture written under a rasterization rate map is in PHYSICAL
 * layout and is remapped where it is read.
 *
 * - A render pass is MAPPED when every attachment is the eye texture's size (level 0) and one of them is
 *   multisampled or already physical. Its attachments (and an in-pass resolve) become physical. An unmapped
 *   pass makes what it writes screen; a clear makes it "any"; a resolve or a full copy carries the source's
 *   layout over.
 * - Pixel shaders remap SV_Position physical -> screen with the map bound at SM50_FOVE_BUFFER_POSITION (the
 *   real map in mapped passes, an all-1.0 identity map elsewhere). Pixel and compute shaders remap reads of
 *   textures whose argument metadata has SM50_FOVE_METADATA_PHYSICAL set screen -> physical with the map at
 *   SM50_FOVE_BUFFER_TEXTURE (always the real map).
 * - Off: nothing is compiled differently and no state is tracked.
 */

#include "Metal.hpp"
#include <atomic>
#include <cstdint>
#include <mutex>

namespace dxmt {

enum FoveLayout : uint8_t {
  FoveLayoutAny = 0,      // never written, or cleared: either layout reads the same
  FoveLayoutScreen = 1,
  FoveLayoutPhysical = 2,
};

struct FoveStats {
  uint64_t frames = 0;
  uint64_t passes = 0;
  uint64_t mapped = 0;
  uint64_t physical_binds = 0;
  uint64_t refused = 0;
  uint64_t odd_reads = 0; // physical texture read where it cannot be remapped (other stages, mips)
  uint64_t copies = 0;    // physical layout carried by a copy or resolve
};

class Foveation {
public:
  /* DXMT_FOVE is not off. Read once; constant for the process. */
  static bool enabled();
  /* DXMT_FOVE_DECODER=rrm (default): shaders use Metal's rasterization_rate_map_decoder on the map's
     parameter buffer; =table: DXMT's per-axis lookup tables (SM50_SHADER_FLAG_FOVEATE_TABLE), same mapping */
  static bool tableDecoder();
  static Foveation &get();

  /* The eye (double-wide) texture size and each eye's straight-ahead point as fractions of its half
     (left x, left y, right x, right y). May be called at any time; the map is rebuilt on the encoder thread. */
  void setEye(uint32_t width, uint32_t height, const float *centres);

  /* encoder thread */
  void init(WMT::Device device);
  bool isEye(uint32_t width, uint32_t height);
  /* the map for the eye size, building it on first use; false when there is none */
  bool ready();
  bool active() const { return active_; }
  void refuse(const char *what);
  void frame(uint64_t frame_id);

  obj_handle_t map() const { return map_; }
  WMT::Buffer mapBuffer() const;      // real map (identity until there is one)
  WMT::Buffer identityBuffer() const;

  FoveStats stats;
  uint64_t trace_frame = 0; // DXMT_FOVE_TRACE=<s>: log every pass decision of one frame
  uint64_t trace_binds = 0;
  bool tracing(uint64_t frame_id) const { return trace_frame && frame_id >= trace_frame && frame_id < trace_frame + 1; }

private:
  Foveation() = default;
  void buildMap();

  WMT::Device device_;
  obj_handle_t map_ = 0;
  obj_handle_t map_buffer_ = 0;
  obj_handle_t identity_map_ = 0;
  obj_handle_t identity_buffer_ = 0;
  obj_handle_t table_buffer_ = 0;
  obj_handle_t identity_table_ = 0;
  bool active_ = true;
  bool failed_ = false;
  int level_ = 0;
  float box_ = 0, ramp_ = 0, floor_ = 1;
  bool identity_ = false;

  std::mutex mutex_;
  uint32_t eye_w_ = 0, eye_h_ = 0;
  float centres_[4] = {0.5f, 0.5f, 0.5f, 0.5f};
  std::atomic<uint32_t> gen_{0};
  uint32_t built_gen_ = ~0u;

  uint64_t last_frame_ = ~0ull;
  double trace_at_ = 0, start_ = 0;
  double last_report_ = 0;
  FoveStats reported_;
};

} // namespace dxmt

extern "C" __attribute__((visibility("default"))) void
dxmt_fove_set_eye(uint32_t width, uint32_t height, const float *centres);
