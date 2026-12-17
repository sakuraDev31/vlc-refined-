/*****************************************************************************
 * frostsoulx_atmos.cpp : Object-based Dolby-style spatial audio renderer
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
#include <cstring>
#include <new>
#include <vector>

#include "frostsoulx/spatial/object_audio_engine.h"

using frostsoulx::spatial::BedChannel;
using frostsoulx::spatial::HeadOrientation;
using frostsoulx::spatial::ObjectAudioConfig;
using frostsoulx::spatial::ObjectAudioEngine;

static int OpenConverter(vlc_object_t *p_this);
static int OpenFilter(vlc_object_t *p_this);

#define ORDER_TEXT N_("Ambisonic order")
#define ORDER_LONGTEXT N_("HOA spatial resolution order (1 = 4ch, 2 = 9ch, 3 = 16ch).")
#define LFE_TEXT N_("LFE sub-bass mix gain")
#define LFE_LONGTEXT N_("Direct low-pass LFE mix gain into binaural output.")
#define HEADTRACK_TEXT N_("Enable head tracking")
#define HEADTRACK_LONGTEXT N_("Rotate the sound field using VLC viewpoint updates.")

vlc_module_begin()
    set_shortname("FrostSoulX Atmos")
    set_description(N_("FrostSoulX object-based 3D spatial audio renderer"))
    set_capability("audio converter", 35)
    set_subcategory(SUBCAT_AUDIO_AFILTER)
    set_callback(OpenConverter)
    add_integer_with_range("frostsoulx-order", 2, 1, 3, ORDER_TEXT, ORDER_LONGTEXT)
    add_float_with_range("frostsoulx-lfe-gain", 0.7071f, 0.0f, 2.0f, LFE_TEXT, LFE_LONGTEXT)
    add_bool("frostsoulx-headtrack", true, HEADTRACK_TEXT, HEADTRACK_LONGTEXT)
    add_shortcut("frostsoulx_atmos")

    add_submodule()
    set_shortname(N_("FrostSoulX Atmos Filter"))
    set_capability("audio filter", 0)
    set_callback(OpenFilter)
    add_shortcut("frostsoulx_atmos")
vlc_module_end()

namespace {

constexpr int kChunkFrames = 512;

struct filter_frostsoulx {
    ObjectAudioEngine engine;
    std::array<int, ObjectAudioEngine::kMaxBeds> chanToBed{};
    unsigned inputChannels = 0;
    std::array<std::vector<float>, ObjectAudioEngine::kMaxBeds> bedScratch;
    std::array<const float *, ObjectAudioEngine::kMaxBeds> bedPtrs{};
    vlc_tick_t lastPts = VLC_TICK_INVALID;
};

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

    ObjectAudioConfig cfg;
    cfg.ambisonicOrder = static_cast<int>(var_InheritInteger(p_filter, "frostsoulx-order"));
    cfg.lfeMixGain = var_InheritFloat(p_filter, "frostsoulx-lfe-gain");
    cfg.enableHeadTracking = var_InheritBool(p_filter, "frostsoulx-headtrack");
    cfg.renderBlock = 128;
    cfg.hrirTaps = 128;

    if (!sys->engine.prepare(static_cast<double>(infmt->i_rate), kChunkFrames, cfg)) {
        delete sys;
        return VLC_EGENERIC;
    }

    sys->inputChannels = infmt->i_channels;
    for (std::size_t b = 0; b < ObjectAudioEngine::kMaxBeds; ++b) {
        sys->bedScratch[b].assign(kChunkFrames, 0.0f);
        sys->bedPtrs[b] = sys->bedScratch[b].data();
    }
    buildChannelMap(infmt, sys);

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
