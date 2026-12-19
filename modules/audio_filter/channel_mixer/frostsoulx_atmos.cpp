/*****************************************************************************
 * frostsoulx_atmos.cpp : Object-based Dolby-style spatial audio renderer
 *                        with parallel soundscape IR & zero-JNI live config
 *                        powered by FrostSoulX ObjectAudioEngine
 *****************************************************************************/

#ifdef HAVE_CONFIG_H
# include "config.h"
#endif

#include <vlc_common.h>
#include <vlc_configuration.h>
#include <vlc_plugin.h>
#include <vlc_aout.h>
#include <vlc_filter.h>
#include <vlc_viewpoint.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <new>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include "frostsoulx/spatial/object_audio_engine.h"

using frostsoulx::spatial::BedChannel;
using frostsoulx::spatial::HeadOrientation;
using frostsoulx::spatial::ObjectAudioConfig;
using frostsoulx::spatial::ObjectAudioEngine;
using frostsoulx::spatial::SoundscapePreset;

static int OpenConverter(vlc_object_t *p_this);
static int OpenFilter(vlc_object_t *p_this);

#define ORDER_TEXT N_("Ambisonic order")
#define ORDER_LONGTEXT N_("HOA spatial resolution order (1 = 4ch, 2 = 9ch, 3 = 16ch).")
#define LFE_TEXT N_("LFE sub-bass mix gain")
#define LFE_LONGTEXT N_("Direct low-pass (<100 Hz) LFE mix gain bypassing HRTF and IR.")
#define HEADTRACK_TEXT N_("Enable head tracking")
#define HEADTRACK_LONGTEXT N_("Rotate the sound field using VLC viewpoint updates.")
#define SOUNDSCAPE_TEXT N_("Soundscape preset")
#define SOUNDSCAPE_LONGTEXT N_("Parallel room soundscape: off, cinema, home, or custom.")
#define IR_PATH_TEXT N_("Custom WAV IR path")
#define IR_PATH_LONGTEXT N_("Path to mono/stereo/true-stereo PCM or float .wav IR (max 4s).")
#define IR_WET_TEXT N_("Soundscape IR wet mix")
#define IR_WET_LONGTEXT N_("Parallel wet soundscape mix level (0.0 to 1.0).")
#define CONFIG_PATH_TEXT N_("Live config file path")
#define CONFIG_PATH_LONGTEXT N_("Key=value file polled every ~200 ms for zero-JNI live updates.")

vlc_module_begin()
    set_shortname("FrostSoulX Atmos")
    set_description(N_("FrostSoulX object-based 3D spatial audio renderer"))
    set_capability("audio converter", 35)
    set_subcategory(SUBCAT_AUDIO_AFILTER)
    set_callback(OpenConverter)
    add_integer_with_range("frostsoulx-order", 2, 1, 3, ORDER_TEXT, ORDER_LONGTEXT)
    add_float_with_range("frostsoulx-lfe-gain", 0.7071f, 0.0f, 2.0f, LFE_TEXT, LFE_LONGTEXT)
    add_bool("frostsoulx-headtrack", true, HEADTRACK_TEXT, HEADTRACK_LONGTEXT)
    add_string("frostsoulx-soundscape", "off", SOUNDSCAPE_TEXT, SOUNDSCAPE_LONGTEXT)
    add_string("frostsoulx-ir-path", "", IR_PATH_TEXT, IR_PATH_LONGTEXT)
    add_float_with_range("frostsoulx-ir-wet", 0.25f, 0.0f, 1.0f, IR_WET_TEXT, IR_WET_LONGTEXT)
    add_string("frostsoulx-config-path", "", CONFIG_PATH_TEXT, CONFIG_PATH_LONGTEXT)
    add_shortcut("frostsoulx_atmos")

    add_submodule()
    set_shortname(N_("FrostSoulX Atmos Filter"))
    set_capability("audio filter", 0)
    set_callback(OpenFilter)
    add_shortcut("frostsoulx_atmos")
vlc_module_end()

namespace {

constexpr int kChunkFrames = 512;

std::string trim(std::string s)
{
    auto notSpace = [](unsigned char ch) { return !std::isspace(ch); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), notSpace));
    s.erase(std::find_if(s.rbegin(), s.rend(), notSpace).base(), s.end());
    return s;
}

std::string toLower(std::string s)
{
    for (char &ch : s)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool parseBool(const std::string &v, bool fallback)
{
    const std::string low = toLower(v);
    if (low == "1" || low == "true" || low == "yes" || low == "on") return true;
    if (low == "0" || low == "false" || low == "no" || low == "off") return false;
    return fallback;
}

SoundscapePreset parseSoundscape(const std::string &v)
{
    const std::string low = toLower(trim(v));
    if (low == "cinema" || low == "hall") return SoundscapePreset::Cinema;
    if (low == "home" || low == "living" || low == "room") return SoundscapePreset::Home;
    if (low == "custom" || low == "wav") return SoundscapePreset::Custom;
    return SoundscapePreset::Off;
}

struct LiveConfigState {
    bool enabled = true;
    SoundscapePreset soundscape = SoundscapePreset::Off;
    std::string irPath;
    float irWet = 0.25f;
    int hoaOrder = 2;
    float lfeGain = 0.7071f;
    bool headTracking = true;
};

struct filter_frostsoulx {
    ObjectAudioEngine engine;
    std::array<int, ObjectAudioEngine::kMaxBeds> chanToBed{};
    unsigned inputChannels = 0;
    std::array<std::vector<float>, ObjectAudioEngine::kMaxBeds> bedScratch;
    std::array<const float *, ObjectAudioEngine::kMaxBeds> bedPtrs{};
    vlc_tick_t lastPts = VLC_TICK_INVALID;

    std::atomic<bool> enabled{true};

    // Non-RT live config watcher state
    std::string configPath;
    LiveConfigState appliedCfg;
    std::atomic<bool> stopWatcher{false};
    std::mutex watcherMutex;
    std::condition_variable watcherCv;
    std::thread watcherThread;
};

void applySoundscapeSelection(filter_frostsoulx *sys,
                              SoundscapePreset preset,
                              const std::string &irPath,
                              bool forceReload)
{
    const bool presetChanged = (preset != sys->appliedCfg.soundscape);
    const bool pathChanged = (irPath != sys->appliedCfg.irPath);
    if (!forceReload && !presetChanged && !pathChanged)
        return;

    if (preset == SoundscapePreset::Off) {
        sys->engine.clearSoundscape();
        sys->appliedCfg.soundscape = SoundscapePreset::Off;
        sys->appliedCfg.irPath = irPath;
        return;
    }

    if (preset == SoundscapePreset::Custom) {
        if (!irPath.empty() && sys->engine.loadSoundscapeWav(irPath)) {
            sys->appliedCfg.soundscape = SoundscapePreset::Custom;
            sys->appliedCfg.irPath = irPath;
        }
        return;
    }

    if (sys->engine.setSoundscapePreset(preset)) {
        sys->appliedCfg.soundscape = preset;
        sys->appliedCfg.irPath = irPath;
    }
}

void reloadConfigFile(filter_frostsoulx *sys)
{
    std::ifstream ifs(sys->configPath);
    if (!ifs.is_open())
        return;

    LiveConfigState next = sys->appliedCfg;
    std::string line;
    while (std::getline(ifs, line)) {
        const auto commentPos = line.find('#');
        if (commentPos != std::string::npos)
            line.erase(commentPos);
        const auto eqPos = line.find('=');
        if (eqPos == std::string::npos)
            continue;

        const std::string key = toLower(trim(line.substr(0, eqPos)));
        const std::string val = trim(line.substr(eqPos + 1));
        if (key.empty()) continue;

        if (key == "enabled") {
            next.enabled = parseBool(val, next.enabled);
        } else if (key == "soundscape") {
            next.soundscape = parseSoundscape(val);
        } else if (key == "ir_path") {
            next.irPath = val;
        } else if (key == "ir_wet") {
            char *end = nullptr;
            const float f = std::strtof(val.c_str(), &end);
            if (end != val.c_str())
                next.irWet = std::clamp(f, 0.0f, 1.0f);
        } else if (key == "hoa_order") {
            char *end = nullptr;
            const long v = std::strtol(val.c_str(), &end, 10);
            if (end != val.c_str())
                next.hoaOrder = static_cast<int>(std::clamp<long>(v, 1, 3));
        } else if (key == "lfe_gain") {
            char *end = nullptr;
            const float f = std::strtof(val.c_str(), &end);
            if (end != val.c_str())
                next.lfeGain = std::clamp(f, 0.0f, 2.0f);
        } else if (key == "head_tracking") {
            next.headTracking = parseBool(val, next.headTracking);
        }
    }

    sys->enabled.store(next.enabled, std::memory_order_relaxed);
    sys->appliedCfg.enabled = next.enabled;

    sys->engine.setSoundscapeWetMix(next.irWet);
    sys->appliedCfg.irWet = next.irWet;

    sys->engine.setLfeGain(next.lfeGain);
    sys->appliedCfg.lfeGain = next.lfeGain;

    sys->engine.setHeadTrackingEnabled(next.headTracking);
    sys->appliedCfg.headTracking = next.headTracking;

    // HOA order requires full binaural matrix rebuild (applied on next stream open/restart).
    sys->appliedCfg.hoaOrder = next.hoaOrder;

    applySoundscapeSelection(sys, next.soundscape, next.irPath, false);
}

void watcherLoop(filter_frostsoulx *sys)
{
    bool haveStat = false;
    long long lastSec = 0;
    long long lastNsec = 0;

    while (!sys->stopWatcher.load(std::memory_order_acquire)) {
        struct stat st {};
        if (stat(sys->configPath.c_str(), &st) == 0) {
#if defined(__APPLE__)
            const long long sec = static_cast<long long>(st.st_mtimespec.tv_sec);
            const long long nsec = static_cast<long long>(st.st_mtimespec.tv_nsec);
#else
            const long long sec = static_cast<long long>(st.st_mtim.tv_sec);
            const long long nsec = static_cast<long long>(st.st_mtim.tv_nsec);
#endif
            if (!haveStat || sec != lastSec || nsec != lastNsec) {
                haveStat = true;
                lastSec = sec;
                lastNsec = nsec;
                reloadConfigFile(sys);
            }
        }
        sys->engine.reclaimRetiredSoundscape();

        std::unique_lock<std::mutex> lk(sys->watcherMutex);
        sys->watcherCv.wait_for(lk, std::chrono::milliseconds(200), [&] {
            return sys->stopWatcher.load(std::memory_order_acquire);
        });
    }
}

void buildChannelMap(const audio_format_t *fmt, filter_frostsoulx *sys)
{
    sys->chanToBed.fill(-1);
    unsigned idx = 0;
    const uint32_t mask = fmt->i_physical_channels;

    auto mapIfPresent = [&](uint32_t flag, BedChannel bed) {
        if ((mask & flag) == flag && idx < fmt->i_channels)
            sys->chanToBed[idx++] = static_cast<int>(bed);
    };

    // Standard VLC wg4 physical channel order
    if (mask & AOUT_CHAN_LEFT)   sys->chanToBed[idx++] = static_cast<int>(BedChannel::L);
    if (mask & AOUT_CHAN_RIGHT && idx < fmt->i_channels)
        sys->chanToBed[idx++] = static_cast<int>(BedChannel::R);

    mapIfPresent(AOUT_CHAN_MIDDLELEFT,  BedChannel::Ls);
    mapIfPresent(AOUT_CHAN_MIDDLERIGHT, BedChannel::Rs);
    mapIfPresent(AOUT_CHAN_REARLEFT,    BedChannel::Lb);
    mapIfPresent(AOUT_CHAN_REARRIGHT,   BedChannel::Rb);
    if (mask & AOUT_CHAN_CENTER && idx < fmt->i_channels)
        sys->chanToBed[idx++] = static_cast<int>(BedChannel::C);
    if (mask & AOUT_CHAN_LFE && idx < fmt->i_channels)
        sys->chanToBed[idx++] = static_cast<int>(BedChannel::LFE);

    // Fallback for unmapped/2ch stereo inputs
    if (idx == 0 && fmt->i_channels >= 1)
        sys->chanToBed[0] = static_cast<int>(BedChannel::L);
    if (idx <= 1 && fmt->i_channels >= 2 && sys->chanToBed[1] < 0)
        sys->chanToBed[1] = static_cast<int>(BedChannel::R);
}

block_t *ProcessAudio(filter_t *p_filter, block_t *p_buf)
{
    auto *sys = reinterpret_cast<filter_frostsoulx *>(p_filter->p_sys);
    if (!p_buf || p_buf->i_nb_samples == 0)
        return p_buf;

    const unsigned totalFrames = p_buf->i_nb_samples;
    const unsigned inCh = sys->inputChannels;

    // Fast stereo bypass if live config sets enabled=false.
    if (!sys->enabled.load(std::memory_order_relaxed) && inCh == 2)
        return p_buf;

    block_t *p_out = block_Alloc(totalFrames * 2 * sizeof(float));
    if (unlikely(!p_out)) {
        block_Release(p_buf);
        return nullptr;
    }

    p_out->i_nb_samples = totalFrames;
    p_out->i_pts = p_buf->i_pts;
    p_out->i_dts = p_buf->i_dts;
    p_out->i_length = vlc_tick_from_samples(totalFrames, p_filter->fmt_out.audio.i_rate);
    sys->lastPts = p_out->i_pts + p_out->i_length;

    const auto *inData = reinterpret_cast<const float *>(p_buf->p_buffer);
    auto *outData = reinterpret_cast<float *>(p_out->p_buffer);

    if (!sys->enabled.load(std::memory_order_relaxed)) {
        // Simple stereo downmix bypass when disabled on multichannel input.
        std::memset(outData, 0, totalFrames * 2 * sizeof(float));
        for (unsigned n = 0; n < totalFrames; ++n) {
            for (unsigned c = 0; c < inCh && c < ObjectAudioEngine::kMaxBeds; ++c) {
                const int b = sys->chanToBed[c];
                const float s = inData[n * inCh + c];
                if (b == static_cast<int>(BedChannel::L) || b == static_cast<int>(BedChannel::Ls) || b == static_cast<int>(BedChannel::Lb))
                    outData[n * 2] += s * 0.7071f;
                else if (b == static_cast<int>(BedChannel::R) || b == static_cast<int>(BedChannel::Rs) || b == static_cast<int>(BedChannel::Rb))
                    outData[n * 2 + 1] += s * 0.7071f;
                else if (b == static_cast<int>(BedChannel::C)) {
                    outData[n * 2] += s * 0.5f;
                    outData[n * 2 + 1] += s * 0.5f;
                }
            }
        }
        block_Release(p_buf);
        return p_out;
    }

    unsigned offset = 0;
    while (offset < totalFrames) {
        const unsigned step = std::min<unsigned>(totalFrames - offset, kChunkFrames);

        for (std::size_t b = 0; b < ObjectAudioEngine::kMaxBeds; ++b)
            std::memset(sys->bedScratch[b].data(), 0, step * sizeof(float));

        const float *chunkIn = inData + offset * inCh;
        for (unsigned c = 0; c < inCh && c < ObjectAudioEngine::kMaxBeds; ++c) {
            const int bedIdx = sys->chanToBed[c];
            if (bedIdx < 0) continue;
            float *dst = sys->bedScratch[static_cast<std::size_t>(bedIdx)].data();
            for (unsigned n = 0; n < step; ++n)
                dst[n] += chunkIn[n * inCh + c];
        }

        sys->engine.processBinaural(
            sys->bedPtrs.data(),
            ObjectAudioEngine::kMaxBeds,
            nullptr,
            0,
            outData + offset * 2,
            static_cast<int>(step));

        offset += step;
    }

    block_Release(p_buf);
    return p_out;
}

void Flush(filter_t *p_filter)
{
    auto *sys = reinterpret_cast<filter_frostsoulx *>(p_filter->p_sys);
    sys->engine.reset();
    sys->lastPts = VLC_TICK_INVALID;
}

void ChangeViewpoint(filter_t *p_filter, const vlc_viewpoint_t *p_vp)
{
    auto *sys = reinterpret_cast<filter_frostsoulx *>(p_filter->p_sys);
    float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
    vlc_viewpoint_to_euler(p_vp, &yaw, &pitch, &roll);
    sys->engine.setHeadOrientation(HeadOrientation{-yaw, pitch, roll});
}

void Close(filter_t *p_filter)
{
    auto *sys = reinterpret_cast<filter_frostsoulx *>(p_filter->p_sys);
    sys->stopWatcher.store(true, std::memory_order_release);
    sys->watcherCv.notify_all();
    if (sys->watcherThread.joinable())
        sys->watcherThread.join();
    delete sys;
}

const struct FilterOpsInit {
    struct vlc_filter_operations ops{};
    FilterOpsInit()
    {
        ops.filter_audio = ProcessAudio;
        ops.flush = Flush;
        ops.change_viewpoint = ChangeViewpoint;
        ops.close = Close;
    }
} g_filter_ops;

std::string inheritStringCopy(filter_t *p_filter, const char *name)
{
    char *raw = var_InheritString(p_filter, name);
    if (!raw) return {};
    std::string out(raw);
    free(raw);
    return out;
}

int OpenCommon(filter_t *p_filter, bool is_converter)
{
    const audio_format_t *infmt = &p_filter->fmt_in.audio;
    const audio_format_t *outfmt = &p_filter->fmt_out.audio;

    if (infmt->i_format != VLC_CODEC_FL32 || outfmt->i_format != VLC_CODEC_FL32)
        return VLC_EGENERIC;
    if (infmt->i_rate != outfmt->i_rate || infmt->i_channels < 2)
        return VLC_EGENERIC;
    if (outfmt->i_channels != 2)
        return VLC_EGENERIC;
    if (is_converter && infmt->i_channels <= 2)
        return VLC_EGENERIC;

    auto *sys = new (std::nothrow) filter_frostsoulx();
    if (!sys)
        return VLC_ENOMEM;

    const std::string soundscapeStr = inheritStringCopy(p_filter, "frostsoulx-soundscape");
    const std::string irPath = inheritStringCopy(p_filter, "frostsoulx-ir-path");
    const std::string configPath = inheritStringCopy(p_filter, "frostsoulx-config-path");

    ObjectAudioConfig cfg;
    cfg.ambisonicOrder = static_cast<int>(var_InheritInteger(p_filter, "frostsoulx-order"));
    cfg.lfeMixGain = var_InheritFloat(p_filter, "frostsoulx-lfe-gain");
    cfg.enableHeadTracking = var_InheritBool(p_filter, "frostsoulx-headtrack");
    cfg.irWetMix = std::clamp(var_InheritFloat(p_filter, "frostsoulx-ir-wet"), 0.0f, 1.0f);
    cfg.soundscape = parseSoundscape(soundscapeStr);
    cfg.renderBlock = 128;
    cfg.hrirTaps = 128;

    if (!sys->engine.prepare(static_cast<double>(infmt->i_rate), kChunkFrames, cfg)) {
        delete sys;
        return VLC_EGENERIC;
    }

    sys->appliedCfg.enabled = true;
    sys->appliedCfg.hoaOrder = cfg.ambisonicOrder;
    sys->appliedCfg.lfeGain = cfg.lfeMixGain;
    sys->appliedCfg.headTracking = cfg.enableHeadTracking;
    sys->appliedCfg.irWet = cfg.irWetMix;
    sys->appliedCfg.soundscape = (cfg.soundscape == SoundscapePreset::Custom) ? SoundscapePreset::Off : cfg.soundscape;

    if (cfg.soundscape == SoundscapePreset::Custom && !irPath.empty()) {
        applySoundscapeSelection(sys, SoundscapePreset::Custom, irPath, true);
    }

    sys->inputChannels = infmt->i_channels;
    for (std::size_t b = 0; b < ObjectAudioEngine::kMaxBeds; ++b) {
        sys->bedScratch[b].assign(kChunkFrames, 0.0f);
        sys->bedPtrs[b] = sys->bedScratch[b].data();
    }
    buildChannelMap(infmt, sys);

    if (!configPath.empty()) {
        sys->configPath = configPath;
        reloadConfigFile(sys);
        sys->stopWatcher.store(false, std::memory_order_release);
        sys->watcherThread = std::thread(watcherLoop, sys);
    }

    p_filter->p_sys = sys;
    p_filter->ops = &g_filter_ops.ops;
    return VLC_SUCCESS;
}

} // namespace

static int OpenConverter(vlc_object_t *p_this)
{
    return OpenCommon(reinterpret_cast<filter_t *>(p_this), true);
}

static int OpenFilter(vlc_object_t *p_this)
{
    return OpenCommon(reinterpret_cast<filter_t *>(p_this), false);
}
