#pragma once

// -----------------------------------------------------------------------------
// Object-based spatial audio engine (Dolby Atmos-style bed + dynamic objects)
// built on top of FrostSoulX's HOA/HRTF/VBAP spatial primitives with an
// optional parallel soundscape IR send (Cinema / Home / custom WAV IR).
//
// Signal flow (Binaural headphone mode):
//   Up to 7.1.4 Bed Channels (L, R, C, LFE, Ls, Rs, Lb, Rb, Ltf, Rtf, Ltr, Rtr)
//     + Up to 32 Dynamic 3D Audio Objects (Coord3D, spread, gain, distance)
//     -> Dry Path: Encode non-LFE beds + objects into HOA bus
//                  -> AmbisonicRotator (optional head tracking)
//                  -> Collapsed HOA -> Binaural HRIR convolution (MimoConvolver)
//     -> Parallel Wet Path (when soundscape IR active & wet_mix > 0):
//                  -> Dialogue-attenuated stereo send (C weighted at 0.22, LFE excluded)
//                  -> 110 Hz 2nd-order Butterworth HPF
//                  -> Non-uniform partitioned convolver (stereo / true-stereo)
//                  -> Equal-power ~50 ms crossfade across live IR swaps
//     -> Sum: dry + wet * wet_mix + bypassed LFE low-pass (<100 Hz)
//     -> Transparent stereo peak limiter -> Interleaved stereo output
//
// Real-time contract: processBinaural() and processDiscrete714() perform no
// heap allocations, no locking, and no I/O.
// -----------------------------------------------------------------------------

#include "frostsoulx/dsp/partitioned_convolver.h"
#include "frostsoulx/dsp/wav_ir_loader.h"
#include "frostsoulx/rt/rt_types.h"
#include "frostsoulx/spatial/ambisonics.h"
#include "frostsoulx/spatial/geometry.h"
#include "frostsoulx/spatial/hrtf.h"
#include "frostsoulx/spatial/spatial_renderer.h"
#include "frostsoulx/spatial/spatial_source.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace frostsoulx::spatial {

enum class BedChannel : std::size_t {
    L = 0,
    R = 1,
    C = 2,
    LFE = 3,
    Ls = 4,
    Rs = 5,
    Lb = 6,
    Rb = 7,
    Ltf = 8,
    Rtf = 9,
    Ltr = 10,
    Rtr = 11,
};

enum class SoundscapePreset {
    Off = 0,
    Cinema = 1,
    Home = 2,
    Custom = 3,
};

struct AudioObject {
    Coord3D position{0.0f, 0.0f, 1.0f}; ///< User coords: X=right, Y=up, Z=front
    float gain = 1.0f;                  ///< Linear object gain [0, 4]
    float spread = 0.0f;                ///< 0 = pinpoint, 1 = diffuse/omnidirectional
    float refDistance = 1.0f;           ///< Reference distance (metres) for 1/d rolloff
    float minDistance = 0.25f;          ///< Clamp distance (metres)
    bool active = false;
};

struct ObjectAudioConfig {
    int ambisonicOrder = 2;
    VirtualArray virtualArray = VirtualArray::Dodeca12;
    std::size_t hrirTaps = 128;
    std::size_t renderBlock = 128;
    float lfeMixGain = 0.70710678f;     ///< -3 dB per L/R ear
    bool enableHeadTracking = true;
    SoundscapePreset soundscape = SoundscapePreset::Off;
    float irWetMix = 0.25f;             ///< Parallel wet send blend [0, 1]
    float centerWetSend = 0.22f;        ///< Lower center/dialogue send weight
};

struct SoundscapeIrBank {
    dsp::MimoConvolver convolver;
    bool trueStereo = false;
    std::size_t taps = 0;
};

class ObjectAudioEngine {
public:
    static constexpr std::size_t kMaxBeds = 12;
    static constexpr std::size_t kNonLfeBeds = 11;
    static constexpr std::size_t kMaxObjects = 32;
    static constexpr std::size_t kRetireSlots = 8;

    ObjectAudioEngine() = default;
    ~ObjectAudioEngine();

    ObjectAudioEngine(const ObjectAudioEngine&) = delete;
    ObjectAudioEngine& operator=(const ObjectAudioEngine&) = delete;

    bool prepare(double sampleRate, int maxFrames, const ObjectAudioConfig& cfg = {});
    void reset() noexcept;

    void setHeadOrientation(const HeadOrientation& o) noexcept;
    void setHeadTrackingEnabled(bool enabled) noexcept;
    void setLfeGain(float gain) noexcept;
    void setSoundscapeWetMix(float wetMix) noexcept;
    void setCenterWetSend(float gain) noexcept;
    void setObject(std::size_t index, const AudioObject& obj) noexcept;
    void clearObjects() noexcept;

    // -------------------------------------------------------------------------
    // Parallel Soundscape IR Control API (control / watcher thread only!)
    // Prepares partitions off the RT thread and swaps atomically with a ~50 ms
    // equal-power crossfade inside processBinaural().
    // -------------------------------------------------------------------------
    bool setSoundscapePreset(SoundscapePreset preset, std::string* errorOut = nullptr);
    bool loadSoundscapeWav(const std::string& wavPath, std::string* errorOut = nullptr);
    bool queueSoundscapeIr(const dsp::ImpulseResponseData& ir);
    void clearSoundscape() noexcept;
    /// Deletes IR banks retired by the real-time thread (call periodically off-RT).
    void reclaimRetiredSoundscape() noexcept;

    /// Render beds (up to 12 channels in BedChannel order) + dynamic objects
    /// to interleaved binaural stereo. Real-time safe.
    bool processBinaural(const float* const* bedChannels, std::size_t numBedChannels,
                         const float* const* objectChannels, std::size_t numObjects,
                         float* FSX_RESTRICT interleavedStereoOut, int frames) noexcept;

    /// Render beds + dynamic objects to discrete 7.1.4 speaker buffers (12 channels
    /// in BedChannel order). Real-time safe.
    bool processDiscrete714(const float* const* bedChannels, std::size_t numBedChannels,
                            const float* const* objectChannels, std::size_t numObjects,
                            float* const* speakerOut12, int frames) noexcept;

    bool ready() const noexcept { return ready_; }
    std::size_t blockSize() const noexcept { return block_; }
    std::size_t latencySamples() const noexcept { return ready_ ? block_ : 0; }
    std::size_t hoaChannels() const noexcept { return hoaChannels_; }
    double sampleRate() const noexcept { return sampleRate_; }
    float soundscapeWetMix() const noexcept { return irWetTarget_.load(std::memory_order_relaxed); }
    bool hasSoundscapeActive() const noexcept { return activeBank_ != nullptr || fadingInBank_ != nullptr; }
    const AudioObject& object(std::size_t index) const noexcept { return objects_[index]; }

private:
    struct ObjectState {
        std::array<float, kMaxAmbisonicChannels> hoaGains{};
        std::array<float, kMaxAmbisonicChannels> prevHoaGains{};
        std::array<float, kNonLfeBeds> vbapGains{};
        std::array<float, kNonLfeBeds> prevVbapGains{};
        bool wasActive = false;
    };

    struct BiquadState {
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f;
        float a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;

        void setHighPass(double sampleRate, float cutoffHz, float q = 0.70710678f) noexcept;
        void reset() noexcept { z1 = 0.0f; z2 = 0.0f; }
        inline float process(float x) noexcept {
            const float y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
    };

    void renderBinauralBlock() noexcept;
    void computeObjectHoaGains(const AudioObject& obj, float* outGains) const noexcept;
    void computeObjectVbapGains(const AudioObject& obj, float* outGains) const noexcept;
    void retireBankFromRt(SoundscapeIrBank* bank) noexcept;
    void applyPeakLimiter(float& left, float& right) noexcept;

    bool ready_ = false;
    double sampleRate_ = 0.0;
    int order_ = 2;
    std::size_t hoaChannels_ = 9;
    std::size_t block_ = 128;
    float outputGain_ = 1.0f;
    std::atomic<float> lfeGain_{0.70710678f};
    std::atomic<bool> enableHeadTracking_{true};

    // Parallel soundscape controls & smoothers.
    std::atomic<float> irWetTarget_{0.25f};
    float irWetCurrent_ = 0.25f;
    float irWetSmoothCoeff_ = 0.01f;
    std::atomic<float> centerWetSend_{0.22f};

    // 1-pole 100 Hz LPF state for LFE channel (bypasses HRTF & IR).
    float lfeLpCoeff_ = 0.013f;
    float lfeLpState_ = 0.0f;

    // 110 Hz 2nd-order Butterworth HPF before wet IR convolution.
    BiquadState wetHpfL_;
    BiquadState wetHpfR_;

    // Transparent stereo peak limiter (threshold 0.96, ceiling 0.98).
    float limiterGain_ = 1.0f;
    float limiterAttackCoeff_ = 0.98f;
    float limiterReleaseCoeff_ = 0.9996f;

    // Lock-free dual-bank IR swap state (RT thread exclusively owns activeBank_/fadingInBank_).
    std::atomic<SoundscapeIrBank*> incomingBank_{nullptr};
    std::atomic<bool> pendingClear_{false};
    SoundscapeIrBank* activeBank_ = nullptr;
    SoundscapeIrBank* fadingInBank_ = nullptr;
    bool fadingToSilence_ = false;
    std::size_t fadeFramesTotal_ = 2400;
    std::size_t fadeFramesDone_ = 0;
    std::array<std::atomic<SoundscapeIrBank*>, kRetireSlots> retiredSlots_{};

    HrtfDatabase hrtf_;
    SpeakerLayout virtualLayout_;
    SpeakerLayout discreteLayout_;
    AmbisonicDecoder decoder_;
    AmbisonicEncoder encoder_;
    AmbisonicRotator rotator_;
    VbapPanner vbap714_;
    dsp::MimoConvolver binaural_;

    // Precomputed HOA encoding gains for the 11 non-LFE 7.1.4 bed speakers.
    std::array<std::array<float, kMaxAmbisonicChannels>, kNonLfeBeds> bedHoaGains_{};
    std::array<AudioObject, kMaxObjects> objects_{};
    std::array<ObjectState, kMaxObjects> objStates_{};

    // Per-block scratch & FIFOs (preallocated in prepare()).
    std::vector<float> hoaStorage_;
    std::vector<float*> hoaPtrs_;
    std::vector<const float*> hoaConstPtrs_;
    std::vector<float> outStorage_;
    std::array<float*, 2> outPtrs_{};

    // Parallel wet send / convolution scratch buffers (preallocated in prepare()).
    std::vector<float> wetInL_;
    std::vector<float> wetInR_;
    std::vector<float> wetOutAL_;
    std::vector<float> wetOutAR_;
    std::vector<float> wetOutBL_;
    std::vector<float> wetOutBR_;

    std::vector<float> bedFifo_;       // kMaxBeds * block_
    std::vector<float> objFifo_;       // kMaxObjects * block_
    std::vector<float> outStereoFifo_; // block_ * 2
    std::size_t inFill_ = 0;
    std::size_t outAvail_ = 0;
    std::size_t outRead_ = 0;
};

} // namespace frostsoulx::spatial
