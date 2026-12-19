#include "frostsoulx/spatial/object_audio_engine.h"

#include "frostsoulx/spatial/rir_generator.h"
#include "frostsoulx/spatial/space_profile.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace frostsoulx::spatial {

namespace {

constexpr float kLimiterThreshold = 0.96f;
constexpr float kLimiterCeiling = 0.98f;
constexpr float kLimiterMinGain = 0.1f;
constexpr float kMaxIrSeconds = 4.0f;
constexpr float kDefaultTargetIrEnergy = 0.35f;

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

void ObjectAudioEngine::BiquadState::setHighPass(double sampleRate, float cutoffHz, float q) noexcept {
    const double w0 = 2.0 * 3.14159265358979323846 * static_cast<double>(cutoffHz) / sampleRate;
    const double cosw0 = std::cos(w0);
    const double alpha = std::sin(w0) / (2.0 * static_cast<double>(q));
    const double a0 = 1.0 + alpha;
    b0 = static_cast<float>(((1.0 + cosw0) * 0.5) / a0);
    b1 = static_cast<float>(-(1.0 + cosw0) / a0);
    b2 = b0;
    a1 = static_cast<float>((-2.0 * cosw0) / a0);
    a2 = static_cast<float>((1.0 - alpha) / a0);
    reset();
}

ObjectAudioEngine::~ObjectAudioEngine() {
    delete activeBank_;
    activeBank_ = nullptr;
    delete fadingInBank_;
    fadingInBank_ = nullptr;
    delete incomingBank_.exchange(nullptr, std::memory_order_acq_rel);
    reclaimRetiredSoundscape();
}

bool ObjectAudioEngine::prepare(double sampleRate, int maxFrames, const ObjectAudioConfig& cfg) {
    ready_ = false;
    if (sampleRate < 8000.0 || maxFrames <= 0) return false;
    if (!rt::isPow2(cfg.renderBlock) || cfg.renderBlock < 32) return false;
    if (!rt::isPow2(cfg.hrirTaps) || cfg.hrirTaps < 32 || cfg.hrirTaps > 512) return false;

    sampleRate_ = sampleRate;
    order_ = std::clamp(cfg.ambisonicOrder, 0, kMaxAmbisonicOrder);
    hoaChannels_ = ambisonicChannels(order_);
    block_ = cfg.renderBlock;
    lfeGain_.store(std::clamp(cfg.lfeMixGain, 0.0f, 2.0f), std::memory_order_relaxed);
    enableHeadTracking_.store(cfg.enableHeadTracking, std::memory_order_relaxed);
    irWetTarget_.store(std::clamp(cfg.irWetMix, 0.0f, 1.0f), std::memory_order_relaxed);
    irWetCurrent_ = irWetTarget_.load(std::memory_order_relaxed);
    centerWetSend_.store(std::clamp(cfg.centerWetSend, 0.0f, 1.0f), std::memory_order_relaxed);

    // ~10 ms parameter smoother for wet_mix (eliminates zipper noise)
    irWetSmoothCoeff_ = 1.0f - std::exp(-1.0f / (0.010f * static_cast<float>(sampleRate)));

    // 100 Hz 1-pole LPF coefficient for LFE (<100 Hz bypasses HRTF & wet IR)
    const float wc = rt::kTwoPi * 100.0f / static_cast<float>(sampleRate);
    lfeLpCoeff_ = std::clamp(wc / (1.0f + wc), 0.001f, 1.0f);
    lfeLpState_ = 0.0f;

    // 110 Hz 2nd-order Butterworth HPF before wet soundscape convolution
    wetHpfL_.setHighPass(sampleRate, 110.0f, 0.70710678f);
    wetHpfR_.setHighPass(sampleRate, 110.0f, 0.70710678f);

    // Transparent stereo peak limiter (~2 ms attack, ~80 ms release)
    limiterGain_ = 1.0f;
    limiterAttackCoeff_ = std::exp(-1.0f / (0.002f * static_cast<float>(sampleRate)));
    limiterReleaseCoeff_ = std::exp(-1.0f / (0.080f * static_cast<float>(sampleRate)));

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

    wetInL_.assign(block_, 0.0f);
    wetInR_.assign(block_, 0.0f);
    wetOutAL_.assign(block_, 0.0f);
    wetOutAR_.assign(block_, 0.0f);
    wetOutBL_.assign(block_, 0.0f);
    wetOutBR_.assign(block_, 0.0f);

    bedFifo_.assign(kMaxBeds * block_, 0.0f);
    objFifo_.assign(kMaxObjects * block_, 0.0f);
    outStereoFifo_.assign(block_ * 2, 0.0f);

    fadeFramesTotal_ = std::max<std::size_t>(block_, static_cast<std::size_t>(std::llround(0.050 * sampleRate_)));
    for (auto& slot : retiredSlots_) slot.store(nullptr, std::memory_order_relaxed);

    reset();
    ready_ = true;

    if (cfg.soundscape == SoundscapePreset::Cinema || cfg.soundscape == SoundscapePreset::Home) {
        setSoundscapePreset(cfg.soundscape);
    }
    return true;
}

void ObjectAudioEngine::reset() noexcept {
    if (binaural_.ready()) binaural_.reset();
    if (activeBank_) activeBank_->convolver.reset();
    if (fadingInBank_) fadingInBank_->convolver.reset();
    rt::vecClear(hoaStorage_.data(), hoaStorage_.size());
    rt::vecClear(outStorage_.data(), outStorage_.size());
    rt::vecClear(wetInL_.data(), wetInL_.size());
    rt::vecClear(wetInR_.data(), wetInR_.size());
    rt::vecClear(wetOutAL_.data(), wetOutAL_.size());
    rt::vecClear(wetOutAR_.data(), wetOutAR_.size());
    rt::vecClear(wetOutBL_.data(), wetOutBL_.size());
    rt::vecClear(wetOutBR_.data(), wetOutBR_.size());
    rt::vecClear(bedFifo_.data(), bedFifo_.size());
    rt::vecClear(objFifo_.data(), objFifo_.size());
    rt::vecClear(outStereoFifo_.data(), outStereoFifo_.size());
    lfeLpState_ = 0.0f;
    wetHpfL_.reset();
    wetHpfR_.reset();
    limiterGain_ = 1.0f;
    irWetCurrent_ = irWetTarget_.load(std::memory_order_relaxed);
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
    if (enableHeadTracking_.load(std::memory_order_relaxed)) rotator_.setOrientation(o);
}

void ObjectAudioEngine::setHeadTrackingEnabled(bool enabled) noexcept {
    enableHeadTracking_.store(enabled, std::memory_order_relaxed);
    if (!enabled) rotator_.setOrientation(HeadOrientation{});
}

void ObjectAudioEngine::setLfeGain(float gain) noexcept {
    lfeGain_.store(std::clamp(gain, 0.0f, 2.0f), std::memory_order_relaxed);
}

void ObjectAudioEngine::setSoundscapeWetMix(float wetMix) noexcept {
    irWetTarget_.store(std::clamp(wetMix, 0.0f, 1.0f), std::memory_order_relaxed);
}

void ObjectAudioEngine::setCenterWetSend(float gain) noexcept {
    centerWetSend_.store(std::clamp(gain, 0.0f, 1.0f), std::memory_order_relaxed);
}

void ObjectAudioEngine::setObject(std::size_t index, const AudioObject& obj) noexcept {
    if (index < kMaxObjects) objects_[index] = obj;
}

void ObjectAudioEngine::clearObjects() noexcept {
    for (auto& o : objects_) o.active = false;
}

void ObjectAudioEngine::retireBankFromRt(SoundscapeIrBank* bank) noexcept {
    if (!bank) return;
    for (auto& slot : retiredSlots_) {
        SoundscapeIrBank* expected = nullptr;
        if (slot.compare_exchange_strong(expected, bank, std::memory_order_release, std::memory_order_relaxed)) {
            return;
        }
    }
    // All retire slots occupied (extremely rare spam-swap); overwrite slot 0 so we
    // remain strictly lock-free & allocation-free on RT thread.
    retiredSlots_[0].exchange(bank, std::memory_order_acq_rel);
}

void ObjectAudioEngine::reclaimRetiredSoundscape() noexcept {
    for (auto& slot : retiredSlots_) {
        SoundscapeIrBank* old = slot.exchange(nullptr, std::memory_order_acquire);
        delete old;
    }
}

bool ObjectAudioEngine::queueSoundscapeIr(const dsp::ImpulseResponseData& ir) {
    if (!ready_ || !ir.valid()) return false;
    const std::size_t maxAllowedTaps = static_cast<std::size_t>(std::llround(kMaxIrSeconds * sampleRate_));
    const std::size_t taps = std::min(ir.taps, maxAllowedTaps);
    if (taps == 0) return false;

    auto bank = std::make_unique<SoundscapeIrBank>();
    bank->trueStereo = ir.trueStereo && !ir.lr.empty() && !ir.rl.empty();
    bank->taps = taps;

    dsp::NonUniformConvolver::Config ccfg;
    ccfg.headBlock = block_;
    ccfg.maxTaps = taps;
    ccfg.maxTiers = 4;
    ccfg.growth = 4;
    ccfg.crossfadeBlocks = 0;

    if (!bank->convolver.prepare(2, 2, ccfg)) return false;

    bank->convolver.loadIr(0, 0, ir.ll.data(), taps);
    bank->convolver.loadIr(1, 1, ir.rr.data(), taps);
    if (bank->trueStereo) {
        bank->convolver.loadIr(0, 1, ir.lr.data(), taps);
        bank->convolver.loadIr(1, 0, ir.rl.data(), taps);
    }

    pendingClear_.store(false, std::memory_order_release);
    SoundscapeIrBank* superseded = incomingBank_.exchange(bank.release(), std::memory_order_acq_rel);
    delete superseded;
    reclaimRetiredSoundscape();
    return true;
}

void ObjectAudioEngine::clearSoundscape() noexcept {
    SoundscapeIrBank* superseded = incomingBank_.exchange(nullptr, std::memory_order_acq_rel);
    delete superseded;
    pendingClear_.store(true, std::memory_order_release);
}

bool ObjectAudioEngine::loadSoundscapeWav(const std::string& wavPath, std::string* errorOut) {
    if (!ready_) {
        if (errorOut) *errorOut = "Engine not prepared";
        return false;
    }
    dsp::ImpulseResponseData ir;
    if (!dsp::loadWavImpulseResponse(wavPath, sampleRate_, ir, kMaxIrSeconds, kDefaultTargetIrEnergy, errorOut)) {
        return false;
    }
    return queueSoundscapeIr(ir);
}

bool ObjectAudioEngine::setSoundscapePreset(SoundscapePreset preset, std::string* errorOut) {
    if (!ready_) {
        if (errorOut) *errorOut = "Engine not prepared";
        return false;
    }
    if (preset == SoundscapePreset::Off) {
        clearSoundscape();
        return true;
    }

    SpaceProfile space = (preset == SoundscapePreset::Cinema)
        ? SpaceProfile::createLargeHall()
        : SpaceProfile::createLivingRoom();

    RirGeneratorConfig rcfg;
    rcfg.sampleRate = sampleRate_;
    const float secs = (preset == SoundscapePreset::Cinema) ? 1.8f : 0.75f;
    rcfg.maxTaps = std::min<std::size_t>(
        static_cast<std::size_t>(std::llround(secs * sampleRate_)),
        static_cast<std::size_t>(std::llround(kMaxIrSeconds * sampleRate_)));
    rcfg.maxIsmOrder = 2;
    rcfg.enableDiffuseTail = true;
    rcfg.diffuseEnergyRatio = (preset == SoundscapePreset::Cinema) ? 0.78f : 0.55f;

    RirGenerator gen(rcfg);
    StereoBrir brir = gen.generateBrir(space);
    if (!brir.valid()) {
        if (errorOut) *errorOut = "Failed generating preset BRIR";
        return false;
    }

    dsp::ImpulseResponseData ir;
    ir.ll = std::move(brir.left);
    ir.rr = std::move(brir.right);
    ir.sampleRate = sampleRate_;
    ir.taps = brir.taps;
    ir.trueStereo = false;
    dsp::normalizeImpulseResponse(ir, kDefaultTargetIrEnergy);
    return queueSoundscapeIr(ir);
}

void ObjectAudioEngine::applyPeakLimiter(float& left, float& right) noexcept {
    const float peak = std::max(std::fabs(left), std::fabs(right));
    const float targetGain = (peak > kLimiterThreshold)
        ? std::max(kLimiterThreshold / peak, kLimiterMinGain)
        : 1.0f;

    if (targetGain < limiterGain_) {
        limiterGain_ += (targetGain - limiterGain_) * (1.0f - limiterAttackCoeff_);
    } else {
        limiterGain_ = std::min(1.0f, limiterGain_ + (1.0f - limiterGain_) * (1.0f - limiterReleaseCoeff_));
    }

    left = std::clamp(left * limiterGain_, -kLimiterCeiling, kLimiterCeiling);
    right = std::clamp(right * limiterGain_, -kLimiterCeiling, kLimiterCeiling);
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
    rt::vecClear(wetInL_.data(), N);
    rt::vecClear(wetInR_.data(), N);

    const float centerSend = centerWetSend_.load(std::memory_order_relaxed);
    const bool htEnabled = enableHeadTracking_.load(std::memory_order_relaxed);
    const float lfeGain = lfeGain_.load(std::memory_order_relaxed);
    const float wetTarget = irWetTarget_.load(std::memory_order_relaxed);

    // 1. Encode all non-LFE bed channels into the dry HOA bus + parallel wet send.
    for (std::size_t b = 0; b < kMaxBeds; ++b) {
        const int immIdx = bedToImmersiveIdx(b);
        if (immIdx < 0) continue; // LFE strictly excluded from HRTF & wet IR
        const float* src = bedFifo_.data() + b * N;
        const auto& gains = bedHoaGains_[static_cast<std::size_t>(immIdx)];
        for (std::size_t c = 0; c < C; ++c) {
            const float g = gains[c];
            if (g != 0.0f) rt::vecAddScaled(hoaPtrs_[c], src, g, N);
        }

        switch (static_cast<BedChannel>(b)) {
            case BedChannel::L:
                rt::vecAddScaled(wetInL_.data(), src, 1.0f, N);
                break;
            case BedChannel::R:
                rt::vecAddScaled(wetInR_.data(), src, 1.0f, N);
                break;
            case BedChannel::C:
                // Reduced dialogue/center send keeps speech crisp and clear.
                rt::vecAddScaled(wetInL_.data(), src, centerSend, N);
                rt::vecAddScaled(wetInR_.data(), src, centerSend, N);
                break;
            case BedChannel::Ls:
            case BedChannel::Lb:
            case BedChannel::Ltf:
            case BedChannel::Ltr:
                rt::vecAddScaled(wetInL_.data(), src, 0.85f, N);
                break;
            case BedChannel::Rs:
            case BedChannel::Rb:
            case BedChannel::Rtf:
            case BedChannel::Rtr:
                rt::vecAddScaled(wetInR_.data(), src, 0.85f, N);
                break;
            case BedChannel::LFE:
                break;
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

        if (obj.active) {
            // Simple constant-power send into parallel wet IR bus.
            const float pan = std::clamp(obj.position.x, -1.0f, 1.0f) * 0.5f + 0.5f;
            const float sendG = std::clamp(obj.gain, 0.0f, 1.5f) * 0.7f;
            const float gl = std::cos(pan * rt::kHalfPi) * sendG;
            const float gr = std::sin(pan * rt::kHalfPi) * sendG;
            rt::vecAddScaled(wetInL_.data(), src, gl, N);
            rt::vecAddScaled(wetInR_.data(), src, gr, N);
        }

        st.prevHoaGains = st.hoaGains;
        st.wasActive = obj.active;
    }

    // 3. Rotate the dry HOA sound field for listener head orientation.
    if (htEnabled && !rotator_.isIdentity()) {
        float frame[kMaxAmbisonicChannels];
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t c = 0; c < C; ++c) frame[c] = hoaPtrs_[c][i];
            rotator_.rotateFrame(frame);
            for (std::size_t c = 0; c < C; ++c) hoaPtrs_[c][i] = frame[c];
        }
    }

    // 4. Convolve shared dry HOA bus -> crisp binaural stereo.
    binaural_.processBlock(hoaConstPtrs_.data(), outPtrs_.data());

    // 5. Pick up any off-thread prepared soundscape IR bank atomically.
    if (SoundscapeIrBank* next = incomingBank_.exchange(nullptr, std::memory_order_acquire)) {
        fadingToSilence_ = false;
        if (activeBank_ == nullptr) {
            activeBank_ = next;
            fadeFramesDone_ = 0;
        } else {
            if (fadingInBank_) retireBankFromRt(fadingInBank_);
            fadingInBank_ = next;
            fadeFramesDone_ = 0;
        }
    } else if (pendingClear_.exchange(false, std::memory_order_acq_rel)) {
        if (fadingInBank_) {
            retireBankFromRt(fadingInBank_);
            fadingInBank_ = nullptr;
        }
        if (activeBank_ != nullptr) {
            fadingToSilence_ = true;
            fadeFramesDone_ = 0;
        }
    }

    // 6. Parallel wet convolution with 110 Hz HPF & ~50 ms equal-power crossfade.
    bool haveWet = false;
    const bool runWet = (activeBank_ != nullptr || fadingInBank_ != nullptr) &&
                        (wetTarget > 1.0e-5f || irWetCurrent_ > 1.0e-5f);
    if (runWet) {
        for (std::size_t n = 0; n < N; ++n) {
            wetInL_[n] = wetHpfL_.process(wetInL_[n]);
            wetInR_[n] = wetHpfR_.process(wetInR_[n]);
        }

        const float* wetInPtrs[2] = {wetInL_.data(), wetInR_.data()};
        if (activeBank_) {
            float* outAPtrs[2] = {wetOutAL_.data(), wetOutAR_.data()};
            activeBank_->convolver.processBlock(wetInPtrs, outAPtrs);
        } else {
            rt::vecClear(wetOutAL_.data(), N);
            rt::vecClear(wetOutAR_.data(), N);
        }
        if (fadingInBank_) {
            float* outBPtrs[2] = {wetOutBL_.data(), wetOutBR_.data()};
            fadingInBank_->convolver.processBlock(wetInPtrs, outBPtrs);
        }
        haveWet = true;
    }

    // 7. Blend dry + parallel wet + bypassed LFE (<100 Hz) + peak limiter.
    const float* lfeSrc = bedFifo_.data() + static_cast<std::size_t>(BedChannel::LFE) * N;
    const float* outL = outPtrs_[0];
    const float* outR = outPtrs_[1];
    const float fadeTotalF = static_cast<float>(std::max<std::size_t>(1, fadeFramesTotal_));

    for (std::size_t n = 0; n < N; ++n) {
        irWetCurrent_ += irWetSmoothCoeff_ * (wetTarget - irWetCurrent_);

        float wetL = 0.0f;
        float wetR = 0.0f;
        if (haveWet) {
            if (fadingInBank_) {
                const float t = std::clamp(static_cast<float>(fadeFramesDone_) / fadeTotalF, 0.0f, 1.0f);
                const float ga = std::cos(t * rt::kHalfPi);
                const float gb = std::sin(t * rt::kHalfPi);
                wetL = wetOutAL_[n] * ga + wetOutBL_[n] * gb;
                wetR = wetOutAR_[n] * ga + wetOutBR_[n] * gb;
                ++fadeFramesDone_;
            } else if (fadingToSilence_) {
                const float t = std::clamp(static_cast<float>(fadeFramesDone_) / fadeTotalF, 0.0f, 1.0f);
                const float ga = std::cos(t * rt::kHalfPi);
                wetL = wetOutAL_[n] * ga;
                wetR = wetOutAR_[n] * ga;
                ++fadeFramesDone_;
            } else {
                wetL = wetOutAL_[n];
                wetR = wetOutAR_[n];
            }
        }

        // LFE <100 Hz bypasses both HRTF and IR completely for punchy sub-bass.
        lfeLpState_ += lfeLpCoeff_ * (lfeSrc[n] - lfeLpState_);
        const float lfe = lfeLpState_ * lfeGain;

        float l = outL[n] * outputGain_ + wetL * irWetCurrent_ + lfe;
        float r = outR[n] * outputGain_ + wetR * irWetCurrent_ + lfe;
        applyPeakLimiter(l, r);

        outStereoFifo_[n * 2] = l;
        outStereoFifo_[n * 2 + 1] = r;
    }

    if (haveWet && fadeFramesDone_ >= fadeFramesTotal_) {
        if (fadingInBank_) {
            retireBankFromRt(activeBank_);
            activeBank_ = fadingInBank_;
            fadingInBank_ = nullptr;
            fadeFramesDone_ = 0;
        } else if (fadingToSilence_) {
            retireBankFromRt(activeBank_);
            activeBank_ = nullptr;
            fadingToSilence_ = false;
            fadeFramesDone_ = 0;
        }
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
