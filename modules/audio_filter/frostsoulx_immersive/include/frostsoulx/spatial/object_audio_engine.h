#pragma once

// -----------------------------------------------------------------------------
// Object-based spatial audio engine (Dolby Atmos-style bed + dynamic objects)
// built on top of FrostSoulX's HOA/HRTF/VBAP spatial primitives.
//
// Signal flow (Binaural headphone mode):
//   Up to 7.1.4 Bed Channels (L, R, C, LFE, Ls, Rs, Lb, Rb, Ltf, Rtf, Ltr, Rtr)
//     + Up to 32 Dynamic 3D Audio Objects (Coord3D, spread, gain, distance)
//     -> Encode non-LFE beds + distance/spread-weighted objects into shared HOA bus
//     -> Sound-field rotation (AmbisonicRotator, optional head tracking)
//     -> Collapsed HOA -> Binaural HRIR convolution (MimoConvolver)
//     -> Delay-matched LFE low-pass direct mix (120 Hz)
//     -> Interleaved stereo output
//
// Signal flow (Discrete 7.1.4 speaker mode):
//   Input beds routed 1:1 to 7.1.4 speakers + LFE
//     + Dynamic 3D objects panned via 3D VBAP (SpeakerLayout::immersive714)
//     -> 12-channel discrete speaker output
//
// Real-time contract: processBinaural() and processDiscrete714() perform no
// heap allocations, no locking, and no I/O.
// -----------------------------------------------------------------------------

#include "frostsoulx/dsp/partitioned_convolver.h"
#include "frostsoulx/rt/rt_types.h"
#include "frostsoulx/spatial/ambisonics.h"
#include "frostsoulx/spatial/geometry.h"
#include "frostsoulx/spatial/hrtf.h"
#include "frostsoulx/spatial/spatial_renderer.h"
#include "frostsoulx/spatial/spatial_source.h"

#include <array>
#include <cstddef>
#include <cstdint>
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
};

class ObjectAudioEngine {
public:
    static constexpr std::size_t kMaxBeds = 12;
    static constexpr std::size_t kNonLfeBeds = 11;
    static constexpr std::size_t kMaxObjects = 32;

    bool prepare(double sampleRate, int maxFrames, const ObjectAudioConfig& cfg = {});
    void reset() noexcept;

    void setHeadOrientation(const HeadOrientation& o) noexcept;
    void setLfeGain(float gain) noexcept;
    void setObject(std::size_t index, const AudioObject& obj) noexcept;
    void clearObjects() noexcept;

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
    const AudioObject& object(std::size_t index) const noexcept { return objects_[index]; }

private:
    struct ObjectState {
        std::array<float, kMaxAmbisonicChannels> hoaGains{};
        std::array<float, kMaxAmbisonicChannels> prevHoaGains{};
        std::array<float, kNonLfeBeds> vbapGains{};
        std::array<float, kNonLfeBeds> prevVbapGains{};
        bool wasActive = false;
    };

    void renderBinauralBlock() noexcept;
    void computeObjectHoaGains(const AudioObject& obj, float* outGains) const noexcept;
    void computeObjectVbapGains(const AudioObject& obj, float* outGains) const noexcept;

    bool ready_ = false;
    double sampleRate_ = 0.0;
    int order_ = 2;
    std::size_t hoaChannels_ = 9;
    std::size_t block_ = 128;
    float outputGain_ = 1.0f;
    float lfeGain_ = 0.70710678f;
    bool enableHeadTracking_ = true;

    // 1-pole 120 Hz LPF state for LFE channel
    float lfeLpCoeff_ = 0.1f;
    float lfeLpState_ = 0.0f;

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

    std::vector<float> bedFifo_;     // kMaxBeds * block_
    std::vector<float> objFifo_;     // kMaxObjects * block_
    std::vector<float> outStereoFifo_; // block_ * 2
    std::size_t inFill_ = 0;
    std::size_t outAvail_ = 0;
    std::size_t outRead_ = 0;
};

} // namespace frostsoulx::spatial
