#include "frostsoulx/dsp/wav_ir_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace frostsoulx::dsp {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline uint16_t readU16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t readU32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t readI24(const uint8_t* p) noexcept {
    int32_t v = static_cast<int32_t>(p[0]) |
                (static_cast<int32_t>(p[1]) << 8) |
                (static_cast<int32_t>(p[2]) << 16);
    if (v & 0x00800000) v |= static_cast<int32_t>(0xFF000000u);
    return v;
}

inline double sinc(double x) noexcept {
    if (std::fabs(x) < 1.0e-8) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

void setError(std::string* err, const char* msg) {
    if (err) *err = msg;
}

float decodeSample(const uint8_t* p, uint16_t audioFormat, uint16_t bitsPerSample) noexcept {
    if (audioFormat == 1) { // PCM
        switch (bitsPerSample) {
            case 8:
                return (static_cast<float>(p[0]) - 128.0f) / 128.0f;
            case 16: {
                int16_t s = 0;
                std::memcpy(&s, p, 2);
                return static_cast<float>(s) / 32768.0f;
            }
            case 24:
                return static_cast<float>(readI24(p)) / 8388608.0f;
            case 32: {
                int32_t s = 0;
                std::memcpy(&s, p, 4);
                return static_cast<float>(static_cast<double>(s) / 2147483648.0);
            }
            default:
                return 0.0f;
        }
    }
    if (audioFormat == 3) { // IEEE float
        if (bitsPerSample == 32) {
            float f = 0.0f;
            std::memcpy(&f, p, 4);
            return std::isfinite(f) ? f : 0.0f;
        }
        if (bitsPerSample == 64) {
            double d = 0.0;
            std::memcpy(&d, p, 8);
            return std::isfinite(d) ? static_cast<float>(d) : 0.0f;
        }
    }
    return 0.0f;
}

} // namespace

std::vector<float> resampleSinc(const float* src,
                                std::size_t srcCount,
                                double srcRate,
                                double dstRate,
                                std::size_t maxDstCount) {
    if (!src || srcCount == 0 || srcRate <= 0.0 || dstRate <= 0.0) return {};

    const bool sameRate = std::fabs(srcRate - dstRate) < 1.0e-3;
    if (sameRate) {
        const std::size_t count = (maxDstCount > 0) ? std::min(srcCount, maxDstCount) : srcCount;
        return std::vector<float>(src, src + count);
    }

    const double ratio = dstRate / srcRate;
    std::size_t dstCount = static_cast<std::size_t>(std::llround(static_cast<double>(srcCount) * ratio));
    if (dstCount == 0) dstCount = 1;
    if (maxDstCount > 0) dstCount = std::min(dstCount, maxDstCount);

    std::vector<float> dst(dstCount, 0.0f);
    // Low-pass cutoff scales down when downsampling to prevent aliasing.
    const double cutoff = std::min(1.0, ratio) * 0.94;
    constexpr int kHalfTaps = 12;
    const double invRatio = 1.0 / ratio;

    for (std::size_t i = 0; i < dstCount; ++i) {
        const double srcPos = static_cast<double>(i) * invRatio;
        const int center = static_cast<int>(std::floor(srcPos));
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -kHalfTaps; k <= kHalfTaps; ++k) {
            const int idx = center + k;
            if (idx < 0 || idx >= static_cast<int>(srcCount)) continue;
            const double d = static_cast<double>(idx) - srcPos;
            const double u = d / static_cast<double>(kHalfTaps);
            if (std::fabs(u) >= 1.0) continue;
            // Hann window * windowed sinc kernel
            const double win = 0.5 * (1.0 + std::cos(kPi * u));
            const double w = sinc(d * cutoff) * win;
            acc += static_cast<double>(src[idx]) * w;
            wsum += w;
        }
        const double out = (std::fabs(wsum) > 1.0e-12) ? (acc / wsum) : 0.0;
        dst[i] = std::isfinite(out) ? static_cast<float>(out) : 0.0f;
    }
    return dst;
}

void normalizeImpulseResponse(ImpulseResponseData& ir, float targetEnergy) {
    if (!ir.valid()) return;
    double sumSq = 0.0;
    float peak = 0.0f;
    auto accumulate = [&](const std::vector<float>& ch) {
        for (std::size_t i = 0; i < ir.taps && i < ch.size(); ++i) {
            const float s = ch[i];
            sumSq += static_cast<double>(s) * static_cast<double>(s);
            peak = std::max(peak, std::fabs(s));
        }
    };

    accumulate(ir.ll);
    accumulate(ir.rr);
    if (ir.trueStereo) {
        accumulate(ir.lr);
        accumulate(ir.rl);
    }

    const int activePaths = ir.trueStereo ? 4 : 2;
    const double meanEnergy = std::sqrt(sumSq / static_cast<double>(activePaths));
    ir.originalEnergy = static_cast<float>(meanEnergy);
    if (meanEnergy < 1.0e-7 || peak < 1.0e-7f) {
        ir.appliedGain = 0.0f;
        return;
    }

    const double clampedTarget = static_cast<double>(std::clamp(targetEnergy, 0.01f, 1.5f));
    double gain = clampedTarget / meanEnergy;
    // Hard safety cap so peak never exceeds 1.0f even for pure Dirac impulses.
    if (static_cast<double>(peak) * gain > 1.0) {
        gain = 1.0 / static_cast<double>(peak);
    }
    // Also avoid amplifying near-silent noise floors excessively.
    gain = std::clamp(gain, 1.0e-4, 32.0);
    ir.appliedGain = static_cast<float>(gain);

    auto scale = [&](std::vector<float>& ch) {
        for (float& s : ch) s = static_cast<float>(static_cast<double>(s) * gain);
    };
    scale(ir.ll);
    scale(ir.rr);
    if (ir.trueStereo) {
        scale(ir.lr);
        scale(ir.rl);
    }
}

bool loadWavImpulseResponse(const std::string& path,
                            double targetSampleRate,
                            ImpulseResponseData& out,
                            float maxSeconds,
                            float targetEnergy,
                            std::string* errorOut) {
    out = ImpulseResponseData{};
    if (path.empty() || targetSampleRate < 8000.0) {
        setError(errorOut, "Invalid IR path or sample rate");
        return false;
    }

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        setError(errorOut, "Unable to open WAV IR file");
        return false;
    }

    const std::streamsize fileSize = ifs.tellg();
    if (fileSize < 44 || fileSize > 128 * 1024 * 1024) {
        setError(errorOut, "WAV IR file size out of supported bounds");
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<std::size_t>(fileSize));
    if (!ifs.read(reinterpret_cast<char*>(bytes.data()), fileSize)) {
        setError(errorOut, "Failed reading WAV IR file");
        return false;
    }

    if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
        std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        setError(errorOut, "Not a RIFF/WAVE file");
        return false;
    }

    bool haveFmt = false;
    bool haveData = false;
    uint16_t audioFormat = 0;
    uint16_t numChannels = 0;
    uint32_t sampleRate = 0;
    uint16_t blockAlign = 0;
    uint16_t bitsPerSample = 0;
    const uint8_t* dataPtr = nullptr;
    uint32_t dataSize = 0;

    std::size_t offset = 12;
    while (offset + 8 <= bytes.size()) {
        const uint8_t* chunkId = bytes.data() + offset;
        const uint32_t chunkSize = readU32(bytes.data() + offset + 4);
        offset += 8;
        if (offset + chunkSize > bytes.size()) {
            break;
        }
        if (std::memcmp(chunkId, "fmt ", 4) == 0 && chunkSize >= 16) {
            audioFormat = readU16(bytes.data() + offset);
            numChannels = readU16(bytes.data() + offset + 2);
            sampleRate = readU32(bytes.data() + offset + 4);
            blockAlign = readU16(bytes.data() + offset + 12);
            bitsPerSample = readU16(bytes.data() + offset + 14);
            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE)
            if (audioFormat == 0xFFFE && chunkSize >= 40) {
                const uint16_t subFormat = readU16(bytes.data() + offset + 24);
                audioFormat = subFormat;
            }
            haveFmt = true;
        } else if (std::memcmp(chunkId, "data", 4) == 0) {
            dataPtr = bytes.data() + offset;
            dataSize = chunkSize;
            haveData = true;
        }
        offset += chunkSize + (chunkSize & 1u);
    }

    if (!haveFmt || !haveData || !dataPtr || dataSize == 0) {
        setError(errorOut, "WAV missing fmt or data chunk");
        return false;
    }
    if (audioFormat != 1 && audioFormat != 3) {
        setError(errorOut, "Unsupported WAV format (must be PCM or IEEE float)");
        return false;
    }
    if (numChannels == 0 || sampleRate < 8000 || bitsPerSample == 0) {
        setError(errorOut, "Invalid WAV channel count, sample rate, or bit depth");
        return false;
    }
    const bool validDepth = (audioFormat == 1 && (bitsPerSample == 8 || bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32)) ||
                            (audioFormat == 3 && (bitsPerSample == 32 || bitsPerSample == 64));
    if (!validDepth) {
        setError(errorOut, "Unsupported WAV bit depth");
        return false;
    }
    const std::size_t bytesPerSample = bitsPerSample / 8;
    const std::size_t frameSize = (blockAlign >= numChannels * bytesPerSample)
        ? blockAlign
        : (numChannels * bytesPerSample);
    if (frameSize == 0) {
        setError(errorOut, "Invalid WAV frame size");
        return false;
    }

    const float clampedMaxSec = std::clamp(maxSeconds, 0.05f, 4.0f);
    const std::size_t maxSrcFrames = static_cast<std::size_t>(
        std::llround(static_cast<double>(clampedMaxSec) * static_cast<double>(sampleRate)));
    const std::size_t totalFrames = std::min<std::size_t>(dataSize / frameSize, maxSrcFrames);
    if (totalFrames == 0) {
        setError(errorOut, "WAV contains zero audio frames");
        return false;
    }

    const std::size_t keepCh = (numChannels >= 4) ? 4 : (numChannels >= 2 ? 2 : 1);
    std::vector<std::vector<float>> rawCh(keepCh, std::vector<float>(totalFrames, 0.0f));
    for (std::size_t f = 0; f < totalFrames; ++f) {
        const uint8_t* framePtr = dataPtr + f * frameSize;
        for (std::size_t c = 0; c < keepCh; ++c) {
            rawCh[c][f] = decodeSample(framePtr + c * bytesPerSample, audioFormat, bitsPerSample);
        }
    }

    const std::size_t maxDstFrames = static_cast<std::size_t>(
        std::llround(static_cast<double>(clampedMaxSec) * targetSampleRate));

    auto resampled = [&](std::size_t c) {
        return resampleSinc(rawCh[c].data(), totalFrames, static_cast<double>(sampleRate), targetSampleRate, maxDstFrames);
    };

    out.sampleRate = targetSampleRate;
    if (keepCh == 1) {
        out.ll = resampled(0);
        out.rr = out.ll;
        out.trueStereo = false;
        out.taps = out.ll.size();
    } else if (keepCh == 2) {
        out.ll = resampled(0);
        out.rr = resampled(1);
        out.taps = std::min(out.ll.size(), out.rr.size());
        out.trueStereo = false;
    } else {
        out.ll = resampled(0);
        out.lr = resampled(1);
        out.rl = resampled(2);
        out.rr = resampled(3);
        out.taps = std::min({out.ll.size(), out.lr.size(), out.rl.size(), out.rr.size()});
        out.trueStereo = true;
    }

    if (!out.valid()) {
        setError(errorOut, "Resampled IR is empty");
        return false;
    }

    normalizeImpulseResponse(out, targetEnergy);
    return true;
}

} // namespace frostsoulx::dsp
