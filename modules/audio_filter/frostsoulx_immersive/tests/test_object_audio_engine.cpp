#include "frostsoulx/spatial/object_audio_engine.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace frostsoulx::spatial;

namespace {

double rms(const float* data, std::size_t count, std::size_t stride = 1, std::size_t offset = 0) {
    double sum = 0.0;
    std::size_t n = 0;
    for (std::size_t i = offset; i < count; i += stride) {
        const double v = static_cast<double>(data[i]);
        sum += v * v;
        ++n;
    }
    return n > 0 ? std::sqrt(sum / static_cast<double>(n)) : 0.0;
}

std::vector<float> makeSine(std::size_t frames, double freqHz, double sampleRate, float amp = 0.5f) {
    std::vector<float> buf(frames, 0.0f);
    for (std::size_t i = 0; i < frames; ++i) {
        buf[i] = amp * std::sin(2.0f * 3.1415926535f * static_cast<float>(freqHz) *
                                static_cast<float>(i) / static_cast<float>(sampleRate));
    }
    return buf;
}

} // namespace

int main() {
    constexpr double kSampleRate = 48000.0;
    constexpr int kBlock = 128;
    constexpr int kTotalFrames = 2048;

    ObjectAudioEngine engine;
    ObjectAudioConfig cfg;
    cfg.ambisonicOrder = 2;
    cfg.renderBlock = kBlock;
    cfg.hrirTaps = 128;
    assert(engine.prepare(kSampleRate, kBlock, cfg));
    assert(engine.ready());
    assert(engine.latencySamples() == kBlock);

    // 1. Dynamic 3D object panned hard LEFT (+X = -2 m in user coords -> -X is left)
    {
        engine.reset();
        engine.clearObjects();
        AudioObject leftObj;
        leftObj.position = Coord3D{-1.5f, 0.0f, 0.5f}; // left and slightly in front
        leftObj.gain = 1.0f;
        leftObj.spread = 0.0f;
        leftObj.active = true;
        engine.setObject(0, leftObj);

        auto mono = makeSine(kTotalFrames, 1000.0, kSampleRate, 0.5f);
        const float* objPtrs[1] = {mono.data()};
        std::vector<float> stereo(kTotalFrames * 2, 0.0f);
        assert(engine.processBinaural(nullptr, 0, objPtrs, 1, stereo.data(), kTotalFrames));

        // Skip initial latency block
        const std::size_t skip = static_cast<std::size_t>(kBlock) * 2;
        const double lRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 0);
        const double rRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 1);
        assert(lRms > rRms * 1.25);

        // Move object to RIGHT (+1.5 m) and verify R > L
        engine.reset();
        leftObj.position = Coord3D{1.5f, 0.0f, 0.5f};
        engine.setObject(0, leftObj);
        std::fill(stereo.begin(), stereo.end(), 0.0f);
        assert(engine.processBinaural(nullptr, 0, objPtrs, 1, stereo.data(), kTotalFrames));
        const double lRms2 = rms(stereo.data() + skip, stereo.size() - skip, 2, 0);
        const double rRms2 = rms(stereo.data() + skip, stereo.size() - skip, 2, 1);
        assert(rRms2 > lRms2 * 1.25);
    }

    // 2. 7.1.4 bed + LFE direct sub-bass bypass (only LFE active -> equal L/R output)
    {
        engine.reset();
        engine.clearObjects();
        auto sub = makeSine(kTotalFrames, 60.0, kSampleRate, 0.6f);
        std::vector<float> zeros(kTotalFrames, 0.0f);
        const float* beds[12] = {
            zeros.data(), zeros.data(), zeros.data(), sub.data(), // L, R, C, LFE
            zeros.data(), zeros.data(), zeros.data(), zeros.data(),
            zeros.data(), zeros.data(), zeros.data(), zeros.data()
        };
        std::vector<float> stereo(kTotalFrames * 2, 0.0f);
        assert(engine.processBinaural(beds, 12, nullptr, 0, stereo.data(), kTotalFrames));
        const std::size_t skip = static_cast<std::size_t>(kBlock) * 2;
        const double lRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 0);
        const double rRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 1);
        assert(lRms > 0.1);
        assert(std::fabs(lRms - rRms) < 1e-5);
    }

    // 3. Discrete 7.1.4 VBAP speaker output: overhead front-left object lights up Ltf
    {
        engine.reset();
        engine.clearObjects();
        AudioObject topObj;
        topObj.position = Coord3D{-1.0f, 1.0f, 1.0f}; // Left, Up, Front -> near Ltf
        topObj.gain = 1.0f;
        topObj.spread = 0.0f;
        topObj.active = true;
        engine.setObject(0, topObj);

        auto mono = makeSine(kBlock * 4, 800.0, kSampleRate, 0.5f);
        const float* objPtrs[1] = {mono.data()};
        std::vector<std::vector<float>> spk(12, std::vector<float>(kBlock * 4, 0.0f));
        float* spkPtrs[12];
        for (int i = 0; i < 12; ++i) spkPtrs[i] = spk[i].data();

        assert(engine.processDiscrete714(nullptr, 0, objPtrs, 1, spkPtrs, kBlock * 4));
        const double ltfRms = rms(spk[static_cast<std::size_t>(BedChannel::Ltf)].data(), kBlock * 4);
        const double rtrRms = rms(spk[static_cast<std::size_t>(BedChannel::Rtr)].data(), kBlock * 4);
        assert(ltfRms > 0.15);
        assert(ltfRms > rtrRms * 3.0);
    }

    // 4. Head tracking rotation: front object rotated +90 deg yaw (turn left) -> appears on RIGHT ear
    {
        engine.reset();
        engine.clearObjects();
        AudioObject frontObj;
        frontObj.position = Coord3D{0.0f, 0.0f, 1.5f}; // straight ahead
        frontObj.gain = 1.0f;
        frontObj.active = true;
        engine.setObject(0, frontObj);
        engine.setHeadOrientation(HeadOrientation{90.0f, 0.0f, 0.0f});

        auto mono = makeSine(kTotalFrames, 1000.0, kSampleRate, 0.5f);
        const float* objPtrs[1] = {mono.data()};
        std::vector<float> stereo(kTotalFrames * 2, 0.0f);
        assert(engine.processBinaural(nullptr, 0, objPtrs, 1, stereo.data(), kTotalFrames));
        const std::size_t skip = static_cast<std::size_t>(kBlock) * 2;
        const double lRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 0);
        const double rRms = rms(stereo.data() + skip, stereo.size() - skip, 2, 1);
        assert(rRms > lRms * 1.25);
    }

    std::cout << "All ObjectAudioEngine checks passed (binaural HOA/HRTF, 7.1.4 LFE, discrete VBAP, head-tracking)\n";
    return 0;
}
