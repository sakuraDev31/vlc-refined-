#include "frostsoulx/spatial/object_audio_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace frostsoulx::spatial {

namespace {

SpeakerLayout makeVirtualLayout(VirtualArray a) {
    switch (a) {
        case VirtualArray::Cube8: return SpeakerLayout::cube8();
        case VirtualArray::Sphere26: return SpeakerLayout::sphere26();
        case VirtualArray::Dodeca12:
        default: return SpeakerLayout::dodeca12();
    }
}

// Map BedChannel index (0..11, skipping LFE=3) -> immersive714 speaker index (0..10).
constexpr int bedToImmersiveIdx(std::size_t bedIdx) noexcept {
    if (bedIdx == 3 || bedIdx >= 12) return -1;
    return static_cast<int>(bedIdx < 3 ? bedIdx : bedIdx - 1);
}

// Map immersive714 speaker index (0..10) -> BedChannel index (0..11).
constexpr std::size_t immersiveToBedIdx(std::size_t immIdx) noexcept {
    return (immIdx < 3) ? immIdx : (immIdx + 1);
}

} // namespace

bool ObjectAudioEngine::prepare(double sampleRate, int maxFrames, const ObjectAudioConfig& cfg) {
    ready_ = false;
    if (sampleRate < 8000.0 || maxFrames <= 0) return false;
    if (!rt::isPow2(cfg.renderBlock) || cfg.renderBlock < 32) return false;
    if (!rt::isPow2(cfg.hrirTaps) || cfg.hrirTaps < 32 || cfg.hrirTaps > 512) return false;

    sampleRate_ = sampleRate;
    order_ = std::clamp(cfg.ambisonicOrder, 0, kMaxAmbisonicOrder);
    hoaChannels_ = ambisonicChannels(order_);
    block_ = cfg.renderBlock;
    lfeGain_ = std::clamp(cfg.lfeMixGain, 0.0f, 2.0f);
    enableHeadTracking_ = cfg.enableHeadTracking;

    // 120 Hz 1-pole LPF coefficient for LFE
    const float wc = rt::kTwoPi * 120.0f / static_cast<float>(sampleRate);
    lfeLpCoeff_ = std::clamp(wc / (1.0f + wc), 0.001f, 1.0f);
    lfeLpState_ = 0.0f;

    if (!hrtf_.buildParametric(sampleRate, cfg.hrirTaps, 10.0f, 15.0f)) return false;

    virtualLayout_ = makeVirtualLayout(cfg.virtualArray);
    if (virtualLayout_.size() < hoaChannels_) {
        virtualLayout_ = SpeakerLayout::sphere26();
    }
    if (!decoder_.prepare(order_, virtualLayout_, true)) return false;

    discreteLayout_ = SpeakerLayout::immersive714();
    if (!vbap714_.prepare(discreteLayout_)) return false;

    encoder_.setOrder(order_);
    rotator_.setOrder(order_);
    rotator_.setOrientation(HeadOrientation{});

    // Collapse virtual speaker decode x HRIR into hoaChannels_ x 2 filters.
    const std::size_t taps = hrtf_.irTaps();
    const std::size_t S = virtualLayout_.size();
    const std::size_t C = hoaChannels_;

    std::vector<float> filters(C * 2 * taps, 0.0f);
    std::vector<float> hrirL(taps, 0.0f);
    std::vector<float> hrirR(taps, 0.0f);
    const std::vector<float>& D = decoder_.matrix();

    for (std::size_t s = 0; s < S; ++s) {
        hrtf_.render(virtualLayout_.positions[s], hrirL.data(), hrirR.data());
        for (std::size_t c = 0; c < C; ++c) {
            const float g = D[s * C + c];
            if (g == 0.0f) continue;
            rt::vecAddScaled(filters.data() + (c * 2) * taps, hrirL.data(), g, taps);
            rt::vecAddScaled(filters.data() + (c * 2 + 1) * taps, hrirR.data(), g, taps);
        }
    }

    dsp::NonUniformConvolver::Config ccfg;
    ccfg.headBlock = block_;
    ccfg.maxTaps = taps;
    ccfg.maxTiers = 1;
    ccfg.growth = 4;
    ccfg.crossfadeBlocks = 0;
    if (!binaural_.prepare(C, 2, ccfg)) return false;

    for (std::size_t c = 0; c < C; ++c) {
        binaural_.loadIr(c, 0, filters.data() + (c * 2) * taps, taps);
        binaural_.loadIr(c, 1, filters.data() + (c * 2 + 1) * taps, taps);
    }

    // Unity-gain normalisation for a centred front source.
    {
        std::array<float, kMaxAmbisonicChannels> enc{};
        evaluateSphericalHarmonics(Vec3{1.0f, 0.0f, 0.0f}, order_, enc.data());
        double peak = 0.0;
        for (int ear = 0; ear < 2; ++ear) {
            std::vector<double> acc(taps, 0.0);
            for (std::size_t c = 0; c < C; ++c) {
                const float* f = filters.data() + (c * 2 + static_cast<std::size_t>(ear)) * taps;
                for (std::size_t n = 0; n < taps; ++n) acc[n] += enc[c] * f[n];
            }
            double sum = 0.0;
            for (std::size_t n = 0; n < taps; ++n) sum += std::fabs(acc[n]);
            peak = std::max(peak, sum);
        }
        outputGain_ = (peak > 1.0e-6) ? static_cast<float>(1.0 / peak) : 1.0f;
        outputGain_ = std::clamp(outputGain_, 1.0e-3f, 32.0f);
    }

    // Precompute HOA encoding gains for the 11 non-LFE bed speakers.
    for (std::size_t s = 0; s < kNonLfeBeds; ++s) {
        bedHoaGains_[s].fill(0.0f);
        const Vec3 dir = discreteLayout_.positions[s].toCartesian().normalized();
        encoder_.gainsFor(dir, bedHoaGains_[s].data());
    }

    hoaStorage_.assign(C * block_, 0.0f);
    hoaPtrs_.resize(C);
    hoaConstPtrs_.resize(C);
    for (std::size_t c = 0; c < C; ++c) {
        hoaPtrs_[c] = hoaStorage_.data() + c * block_;
        hoaConstPtrs_[c] = hoaPtrs_[c];
    }

    outStorage_.assign(2 * block_, 0.0f);
    outPtrs_ = {outStorage_.data(), outStorage_.data() + block_};

    bedFifo_.assign(kMaxBeds * block_, 0.0f);
    objFifo_.assign(kMaxObjects * block_, 0.0f);
    outStereoFifo_.assign(block_ * 2, 0.0f);

    reset();
    ready_ = true;
    return true;
}

void ObjectAudioEngine::reset() noexcept {
    if (binaural_.ready()) binaural_.reset();
    rt::vecClear(hoaStorage_.data(), hoaStorage_.size());
    rt::vecClear(outStorage_.data(), outStorage_.size());
    rt::vecClear(bedFifo_.data(), bedFifo_.size());
    rt::vecClear(objFifo_.data(), objFifo_.size());
    rt::vecClear(outStereoFifo_.data(), outStereoFifo_.size());
    lfeLpState_ = 0.0f;
    inFill_ = 0;
    outAvail_ = block_;
    outRead_ = 0;
    for (auto& st : objStates_) {
        st.hoaGains.fill(0.0f);
        st.prevHoaGains.fill(0.0f);
        st.vbapGains.fill(0.0f);
        st.prevVbapGains.fill(0.0f);
        st.wasActive = false;
    }
}

void ObjectAudioEngine::setHeadOrientation(const HeadOrientation& o) noexcept {
    if (enableHeadTracking_) rotator_.setOrientation(o);
}

void ObjectAudioEngine::setLfeGain(float gain) noexcept {
    lfeGain_ = std::clamp(gain, 0.0f, 2.0f);
}

void ObjectAudioEngine::setObject(std::size_t index, const AudioObject& obj) noexcept {
    if (index < kMaxObjects) objects_[index] = obj;
}

void ObjectAudioEngine::clearObjects() noexcept {
    for (auto& o : objects_) o.active = false;
}

void ObjectAudioEngine::computeObjectHoaGains(const AudioObject& obj, float* outGains) const noexcept {
    const Vec3 eng = obj.position.toEngineCoords();
    const float dist = std::max(eng.length(), std::max(obj.minDistance, 0.01f));
    const float refD = std::max(obj.refDistance, 0.05f);
    const float atten = std::clamp(refD / dist, 0.0f, 1.0f);
    const float gain = std::clamp(obj.gain, 0.0f, 4.0f) * atten;
    const Vec3 dir = eng.normalized();

    encoder_.gainsFor(dir, outGains);

    // Spread [0..1] attenuates higher-order spherical harmonics (l >= 1) while
    // keeping W (l = 0) constant so diffuse objects widen smoothly.
    const float spread = rt::clampUnit(obj.spread);
    const float directionalScale = 1.0f - spread;
    outGains[0] *= gain;
    for (std::size_t c = 1; c < hoaChannels_; ++c) {
        outGains[c] *= gain * directionalScale;
    }
}

void ObjectAudioEngine::computeObjectVbapGains(const AudioObject& obj, float* outGains) const noexcept {
    const Vec3 eng = obj.position.toEngineCoords();
    const float dist = std::max(eng.length(), std::max(obj.minDistance, 0.01f));
    const float refD = std::max(obj.refDistance, 0.05f);
    const float atten = std::clamp(refD / dist, 0.0f, 1.0f);
    const float gain = std::clamp(obj.gain, 0.0f, 4.0f) * atten;

    const Vec3 dir = eng.normalized();
    vbap714_.gainsForSpread(dir, rt::clampUnit(obj.spread), outGains);
    for (std::size_t s = 0; s < kNonLfeBeds; ++s) {
        outGains[s] *= gain;
    }
}

void ObjectAudioEngine::renderBinauralBlock() noexcept {
    const std::size_t C = hoaChannels_;
    const std::size_t N = block_;
    rt::vecClear(hoaStorage_.data(), hoaStorage_.size());

    // 1. Encode all non-LFE bed channels into the shared HOA bus.
    for (std::size_t b = 0; b < kMaxBeds; ++b) {
        const int immIdx = bedToImmersiveIdx(b);
        if (immIdx < 0) continue;
        const float* src = bedFifo_.data() + b * N;
        const auto& gains = bedHoaGains_[static_cast<std::size_t>(immIdx)];
        for (std::size_t c = 0; c < C; ++c) {
            const float g = gains[c];
            if (g != 0.0f) rt::vecAddScaled(hoaPtrs_[c], src, g, N);
        }
    }

    // 2. Encode all active dynamic 3D objects with per-block gain ramping.
    const float invN = 1.0f / static_cast<float>(N);
    for (std::size_t i = 0; i < kMaxObjects; ++i) {
        const AudioObject& obj = objects_[i];
        ObjectState& st = objStates_[i];
        if (!obj.active && !st.wasActive) continue;

        if (obj.active) {
            computeObjectHoaGains(obj, st.hoaGains.data());
            if (!st.wasActive) {
                st.prevHoaGains = st.hoaGains;
            }
        } else {
            st.hoaGains.fill(0.0f);
        }

        const float* src = objFifo_.data() + i * N;
        for (std::size_t c = 0; c < C; ++c) {
            const float g0 = st.prevHoaGains[c];
            const float g1 = st.hoaGains[c];
            if (g0 == 0.0f && g1 == 0.0f) continue;
            const float dg = (g1 - g0) * invN;
            float g = g0;
            float* dst = hoaPtrs_[c];
            for (std::size_t n = 0; n < N; ++n) {
                dst[n] += src[n] * g;
                g += dg;
            }
        }
        st.prevHoaGains = st.hoaGains;
        st.wasActive = obj.active;
    }

    // 3. Rotate the sound field for listener head orientation.
    if (enableHeadTracking_ && !rotator_.isIdentity()) {
        float frame[kMaxAmbisonicChannels];
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t c = 0; c < C; ++c) frame[c] = hoaPtrs_[c][i];
            rotator_.rotateFrame(frame);
            for (std::size_t c = 0; c < C; ++c) hoaPtrs_[c][i] = frame[c];
        }
    }

    // 4. Convolve shared HOA bus -> binaural stereo.
    binaural_.processBlock(hoaConstPtrs_.data(), outPtrs_.data());

    // 5. Interleave, apply unity normalisation + low-passed LFE direct mix.
    const float* lfeSrc = bedFifo_.data() + static_cast<std::size_t>(BedChannel::LFE) * N;
    const float* outL = outPtrs_[0];
    const float* outR = outPtrs_[1];
    for (std::size_t n = 0; n < N; ++n) {
        lfeLpState_ += lfeLpCoeff_ * (lfeSrc[n] - lfeLpState_);
        const float lfe = lfeLpState_ * lfeGain_;
        outStereoFifo_[n * 2]     = outL[n] * outputGain_ + lfe;
        outStereoFifo_[n * 2 + 1] = outR[n] * outputGain_ + lfe;
    }
}

bool ObjectAudioEngine::processBinaural(const float* const* bedChannels, std::size_t numBedChannels,
                                        const float* const* objectChannels, std::size_t numObjects,
                                        float* FSX_RESTRICT interleavedStereoOut, int frames) noexcept {
    if (!ready_ || !interleavedStereoOut || frames < 0) return false;
    if (frames == 0) return true;

    const std::size_t beds = std::min(numBedChannels, kMaxBeds);
    const std::size_t objs = std::min(numObjects, kMaxObjects);
    const std::size_t total = static_cast<std::size_t>(frames);
    std::size_t pos = 0;

    while (pos < total) {
        const std::size_t avail = total - pos;
        const std::size_t need = block_ - inFill_;
        const std::size_t step = std::min(avail, std::min(need, outAvail_));

        // Copy input bed & object frames into block FIFOs; zero unused channels.
        for (std::size_t b = 0; b < kMaxBeds; ++b) {
            float* dst = bedFifo_.data() + b * block_ + inFill_;
            if (b < beds && bedChannels && bedChannels[b]) {
                std::memcpy(dst, bedChannels[b] + pos, step * sizeof(float));
            } else {
                rt::vecClear(dst, step);
            }
        }
        for (std::size_t i = 0; i < kMaxObjects; ++i) {
            float* dst = objFifo_.data() + i * block_ + inFill_;
            if (i < objs && objects_[i].active && objectChannels && objectChannels[i]) {
                std::memcpy(dst, objectChannels[i] + pos, step * sizeof(float));
            } else {
                rt::vecClear(dst, step);
            }
        }

        // Copy already-rendered binaural stereo samples out.
        std::memcpy(interleavedStereoOut + pos * 2,
                    outStereoFifo_.data() + outRead_ * 2,
                    step * 2 * sizeof(float));

        inFill_ += step;
        outRead_ += step;
        outAvail_ -= step;
        pos += step;

        if (inFill_ == block_) {
            renderBinauralBlock();
            inFill_ = 0;
            outAvail_ = block_;
            outRead_ = 0;
        }
    }
    return true;
}

bool ObjectAudioEngine::processDiscrete714(const float* const* bedChannels, std::size_t numBedChannels,
                                           const float* const* objectChannels, std::size_t numObjects,
                                           float* const* speakerOut12, int frames) noexcept {
    if (!ready_ || !speakerOut12 || frames < 0) return false;
    if (frames == 0) return true;

    const std::size_t N = static_cast<std::size_t>(frames);
    const std::size_t beds = std::min(numBedChannels, kMaxBeds);
    const std::size_t objs = std::min(numObjects, kMaxObjects);

    // 1. Copy input beds directly to matching 7.1.4 speaker outputs.
    for (std::size_t b = 0; b < kMaxBeds; ++b) {
        if (!speakerOut12[b]) return false;
        if (b < beds && bedChannels && bedChannels[b]) {
            std::memcpy(speakerOut12[b], bedChannels[b], N * sizeof(float));
        } else {
            rt::vecClear(speakerOut12[b], N);
        }
    }

    // 2. Pan each active 3D object over the 11 non-LFE speakers using 3D VBAP.
    const float invN = 1.0f / static_cast<float>(N);
    for (std::size_t i = 0; i < objs; ++i) {
        const AudioObject& obj = objects_[i];
        ObjectState& st = objStates_[i];
        if (!obj.active && !st.wasActive) continue;
        if (!objectChannels || !objectChannels[i]) continue;

        if (obj.active) {
            computeObjectVbapGains(obj, st.vbapGains.data());
            if (!st.wasActive) {
                st.prevVbapGains = st.vbapGains;
            }
        } else {
            st.vbapGains.fill(0.0f);
        }

        const float* src = objectChannels[i];
        for (std::size_t s = 0; s < kNonLfeBeds; ++s) {
            const float g0 = st.prevVbapGains[s];
            const float g1 = st.vbapGains[s];
            if (g0 == 0.0f && g1 == 0.0f) continue;
            const float dg = (g1 - g0) * invN;
            float g = g0;
            float* dst = speakerOut12[immersiveToBedIdx(s)];
            for (std::size_t n = 0; n < N; ++n) {
                dst[n] += src[n] * g;
                g += dg;
            }
        }
        st.prevVbapGains = st.vbapGains;
        st.wasActive = obj.active;
    }

    return true;
}

} // namespace frostsoulx::spatial
