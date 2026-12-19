#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace frostsoulx::dsp {

/// Loaded impulse response matrix supporting mono, stereo, and 4-channel true-stereo.
/// Stored as non-interleaved paths:
///   - Mono / Stereo: LL = left (or mono), RR = right (or mono), LR/RL empty.
///   - True-Stereo (4ch): [LL, LR, RL, RR].
struct ImpulseResponseData {
    std::vector<float> ll;
    std::vector<float> lr;
    std::vector<float> rl;
    std::vector<float> rr;
    double sampleRate = 48000.0;
    std::size_t taps = 0;
    bool trueStereo = false;
    float originalEnergy = 0.0f;
    float appliedGain = 1.0f;

    bool valid() const noexcept {
        return taps > 0 && ll.size() >= taps && rr.size() >= taps;
    }
};

/// Loads PCM (8/16/24/32-bit) or IEEE float (32/64-bit) WAV impulse responses
/// (including WAVE_FORMAT_EXTENSIBLE), caps length at `maxSeconds` (default 4.0s),
/// resamples to `targetSampleRate` using a windowed-sinc filter, and applies
/// energy/RMS loudness normalization to prevent level spikes when switching IRs.
bool loadWavImpulseResponse(const std::string& path,
                            double targetSampleRate,
                            ImpulseResponseData& out,
                            float maxSeconds = 4.0f,
                            float targetEnergy = 0.35f,
                            std::string* errorOut = nullptr);

/// Resamples a single channel using a Hann-windowed sinc interpolator.
std::vector<float> resampleSinc(const float* src,
                                std::size_t srcCount,
                                double srcRate,
                                double dstRate,
                                std::size_t maxDstCount = 0);

/// Normalizes IR energy (L2 norm across active channels) and guards peak <= 1.0f.
void normalizeImpulseResponse(ImpulseResponseData& ir, float targetEnergy = 0.35f);

} // namespace frostsoulx::dsp
