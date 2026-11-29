#include "sdca/core/isa.h"
#if SDCA_ISA_FIRST(SDCA_LOSS_LOG_SOFTMAX_H)
#if SDCA_ISA_ID == 1
#define SDCA_LOSS_LOG_SOFTMAX_H1 1
#elif SDCA_ISA_ID == 2
#define SDCA_LOSS_LOG_SOFTMAX_H2 1
#elif SDCA_ISA_ID == 3
#define SDCA_LOSS_LOG_SOFTMAX_H3 1
#else
#define SDCA_LOSS_LOG_SOFTMAX_H4 1
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "sdca/core/reduce.h"

SDCA_ISA_BEGIN
namespace loss {
namespace log_softmax {

// As in probability-target cross-entropy, sum the competitors separately from the
// first maximum. Keeping the original logits across autograd preserves tiny gradients
// that would be lost by exponentiating the bfloat16 forward output.
using A = core::Lanes<float, core::isa::native, 4>;

inline void forward(const bfloat16* x, size_t c, bfloat16* y, int64_t& winner, float& tail) {
  bool valid = true;
  const float m = core::maximum<A>(x, c, valid);
  const bool regular = valid && std::isfinite(m);
  winner = regular ? static_cast<int64_t>(core::find_at_least<A>(x, 0, c, m)) : 0;
  tail = regular ? static_cast<float>(core::exp_sum_except<A>(x, c, winner, m))
                 : std::numeric_limits<float>::quiet_NaN();
  const float norm = std::log1p(tail);
  core::each<A>(
      x, c, m, [&](const A& v, size_t j, int count) { core::store(y + j, (v - m) - norm, count); });
}

using D = typename core::Accumulator<A>::lanes_type;

inline void store_gradient(bfloat16* out, const D& g, int count) {
  const A near = core::narrow(g);
  const auto bits = core::bits(near);
  A::mask_type midway;
  for (int k = 0; k < A::chains; ++k) midway.v[k] = (bits.v[k] & 0xffff) == 0x8000;
  // Only float intermediates exactly halfway between bfloat16s can double-round.
  if (core::any(midway))
    core::store(out, g, count);
  else
    core::store(out, near, count);
}

inline void backward(const bfloat16* x, const bfloat16* g, size_t c, size_t winner, float tail,
                     bfloat16* out) {
  D rest = D::zero();
  core::each<A>(g, c, 0.f, [&](const A& v, size_t j, int) {
    rest += core::widen(core::with_lane(v, j, winner, 0.f));
  });
  const double r = core::sum(rest), top_g = core::to_work<float>(g[winner]);
  const float m = core::to_work<float>(x[winner]);
  // A large upstream can bring an exponential smaller than float's range back into
  // bfloat16. A large winning cotangent may similarly amplify a tiny saved tail.
  const bool tiny = tail < std::numeric_limits<float>::min() && std::abs(top_g) > 1.;
  const double accurate_tail = tiny ? core::exp_sum_except<D>(x, c, winner, m) : tail;
  const double inv = 1. / (1. + accurate_tail), scale = (r + top_g) * inv;
  // The wide float exponential is normal down to exp(-132). At a scale below 2^54,
  // entries smaller than that contribute less than half a bfloat16 subnormal.
  if (std::abs(scale) > 18014398509481984.0) {
    core::each<A>(x, c, m, [&](const A& v, size_t j, int count) {
      const D t = core::widen(core::load<A>(g + j, count, 0.f));
      const D e = core::exp_nonpositive(core::widen(v) - static_cast<double>(m));
      store_gradient(out + j, t - e * scale, count);
    });
  } else {
    const double factor = scale * core::Wide<float>::unwide();
    core::each<A>(x, c, m, [&](const A& v, size_t j, int count) {
      const A e = core::exp_nonpositive_wide(v - m);
      const D t = core::widen(core::load<A>(g + j, count, 0.f));
      store_gradient(out + j, t - core::widen(e) * factor, count);
    });
  }
  out[winner] = core::to_storage<bfloat16>((top_g * accurate_tail - r) * inv);
}

}  // namespace log_softmax
}  // namespace loss
SDCA_ISA_END
#endif
