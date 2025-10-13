/*
  ==============================================================================
    Basic framework code for a JUCE plugin processor.
  ==============================================================================
*/

#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "dsp/BrtConfiguration.hpp"
#include "dsp/ConvolutionStage.hpp"
#include <algorithm>
#include <cmath>

namespace { // anonymous: helpers and file-local utilities

// ---- Debug verbosity switch (reduces log noise in Debug builds) ----
#if JUCE_DEBUG
static constexpr bool kLogVerbose = false; // enable temporarily for detailed logs
#define LOGV(x) do { if (kLogVerbose) { DBG(x); } } while(0)
#else
#define LOGV(x) do {} while(0)
#endif

// --- Stage-1 per-source makeup from JSON ---
static constexpr bool  kApplyJsonIrGains   = true;  // enable per-IR gain compensation
static constexpr float kSourceHeadroomDb   = 8.0f;  // fixed headroom used in compensation

// --- Fixed make-up gains (dB) per stage ---
// Keep these small, stage-specific trims are easier to reason about
static constexpr float kRoomMakeup_dB  = +0.0f;  // Stage 1: room/mono IRs
static constexpr float kBrtMakeup_dB   = -2.0f;  // Stage 2: BRT
static constexpr float kHpTfMakeup_dB  = +18.0f; // Stage 3: HpTF

// Simple dB→linear helper
static inline float dBtoLin (float dB) noexcept
{
    return juce::Decibels::decibelsToGain (dB);
}

// Extract display names from scanned HRTF entries
static juce::StringArray toNames (const juce::Array<HrtfEntry>& entries)
{
    juce::StringArray names;
    for (auto& e : entries) names.add (e.displayName);
    if (names.isEmpty()) names.add ("None");
    if (names.size() == 1) names.add ("-"); // ensure a valid 2-choice parameter
    return names;
}

// Scan available room-layout JSONs and return sorted names (without extension)
static juce::StringArray scanLayoutNames()
{
    juce::StringArray names;
    auto dir = BRTConfiguration::resolveLayoutsDir();
    if (dir.isDirectory())
    {
        for (auto entry : juce::RangedDirectoryIterator (dir, false, "*.json", juce::File::findFiles))
            names.add (entry.getFile().getFileNameWithoutExtension());
    }

    // Sort alphabetically; this must match later index-based access when reloading
    names.sort (true);

    if (names.isEmpty()) names.add ("None");
    if (names.size() == 1) names.add ("-");
    return names;
}

// Keep only valid entries, then stable-sort by host_channel (0..S-1)
static std::vector<SpeakerConfig> sortByHostChannel (std::vector<SpeakerConfig> v)
{
    auto original = v;

    // Remove invalid host_channel entries
    v.erase (std::remove_if (v.begin(), v.end(),
                             [] (const SpeakerConfig& s) { return s.host_channel < 0; }),
             v.end());

    // Fallback: if now empty, return the original and log what we saw
    if (v.empty())
    {
        LOGV("[sortByHostChannel] fallback=original entries=" << (int) original.size());
        for (size_t i = 0; i < original.size(); ++i)
            LOGV("  orig idx=" << (int) i
                              << " host_channel=" << original[i].host_channel
                              << " id=" << original[i].id);
        return original;
    }

    // Stable sort keeps original order for equal host_channel values
    std::stable_sort (v.begin(), v.end(),
                      [] (const SpeakerConfig& a, const SpeakerConfig& b)
                      { return a.host_channel < b.host_channel; });

    LOGV("[sortByHostChannel] sorted entries=" << (int) v.size());
    for (size_t i = 0; i < v.size(); ++i)
        LOGV("  idx=" << (int) i
                     << " host_channel=" << v[i].host_channel
                     << " id=" << v[i].id);
    return v;
}

// Convert meters to fractional samples using a given sampleRate and speed of sound
static float metersToSamples (double meters, double sampleRate, double c) noexcept
{
    if (sampleRate <= 0.0) return 0.0f;
    const double t = meters / c;     // seconds
    return (float) (t * sampleRate); // fractional samples are allowed
}

// Sum of stage-1 convolution latency and the maximum relative propagation delay
static int calcTotalLatencySamples (const ConvolutionStage& conv,
                                    const std::vector<float>& delaySamples)
{
    const int convLat = conv.getLatencySamples();

    float maxProp = 0.0f;
    for (float d : delaySamples)
        maxProp = juce::jmax (maxProp, d);

    const int propLat = (int) std::ceil (maxProp); // host expects integer samples
    return convLat + propLat;
}

// Apply yaw as a negative rotation of the world around +Z (right-hand)
static inline void applyListenerYaw (Common::CTransform& T, float yawDegrees)
{
    const float yawRad = juce::degreesToRadians (-yawDegrees);
    T.Rotate (Common::CVector3 (0.0f, 0.0f, 1.0f), yawRad);
}

// Apply pitch as a negative rotation of the world around +Y
static inline void applyListenerPitch (Common::CTransform& T, float pitchDegrees)
{
    const float pitchRad = juce::degreesToRadians (-pitchDegrees);
    T.Rotate (Common::CVector3 (0.0f, 1.0f, 0.0f), pitchRad);
}

// Apply roll as a negative rotation of the world around +X
static inline void applyListenerRoll (Common::CTransform& T, float rollDegrees)
{
    const float rollRad = juce::degreesToRadians (-rollDegrees);
    T.Rotate (Common::CVector3 (1.0f, 0.0f, 0.0f), rollRad);
}

// --- HpTF helpers (local to the processor; separate from HRTF JSON) ---
static juce::File resolveHpTfDir()
{
    // Same directory structure as HRTF: .../resources/hrtf → .../resources/hptf
    auto hrtfDir = BRTConfiguration::resolveHrtfDir();
    return hrtfDir.getParentDirectory().getChildFile ("hptf");
}

struct HpTfEntry { juce::File file; juce::String display; };

// Scan a folder for *.wav HpTF files and return a sorted list
static juce::Array<HpTfEntry> scanHpTfDirectory (const juce::File& dir)
{
    juce::Array<HpTfEntry> out;
    if (dir.isDirectory())
    {
        juce::Array<juce::File> files;
        for (auto it : juce::RangedDirectoryIterator (dir, false, "*.wav", juce::File::findFiles))
            files.add (it.getFile());

        std::sort (files.begin(), files.end(),
                   [] (const juce::File& a, const juce::File& b){ return a.getFileName() < b.getFileName(); });

        for (auto& f : files) out.add({ f, f.getFileNameWithoutExtension() });
    }
    return out;
}

// Convert HpTF scan result to a choice list
static juce::StringArray toHpTfNames (const juce::Array<HpTfEntry>& list)
{
    juce::StringArray names;
    for (auto& e : list) names.add (e.display);
    if (names.isEmpty()) names.add ("None");
    if (names.size() == 1) names.add ("-");
    return names;
}

// Write stereo (L/R) to the first two host output channels and clear all others.
// This avoids host pass-through of inactive outputs.
static void writeStereoToAllTrackChans (juce::AudioBuffer<float>& trackBuf,
                                        const juce::AudioBuffer<float>& stereo)
{
    jassert (stereo.getNumChannels() == 2);
    const int nSamp = trackBuf.getNumSamples();
    const int nCh   = trackBuf.getNumChannels();

    if (nCh > 0) trackBuf.copyFrom (0, 0, stereo, 0, 0, nSamp);
    if (nCh > 1) trackBuf.copyFrom (1, 0, stereo, 1, 0, nSamp);

    // Important: silence any remaining channels to prevent pass-through
    for (int ch = 2; ch < nCh; ++ch)
        trackBuf.clear (ch, 0, nSamp);
}

// Utility to clear tail channels while keeping the first N intact
static inline void clearTailChannels (juce::AudioBuffer<float>& buf, int keepFirstN)
{
    const int nCh = buf.getNumChannels();
    if (keepFirstN < 0) keepFirstN = 0;
    if (keepFirstN > nCh) keepFirstN = nCh;
    for (int ch = keepFirstN; ch < nCh; ++ch)
        buf.clear (ch, 0, buf.getNumSamples());
}

// Apply per-source makeup gains derived from JSON (gain_db) + global headroom.
// Formula here: makeup_dB = -gain_db - kSourceHeadroomDb
static void applyPerSourceMakeupGainsFromJson (ConvolutionStage& conv,
                                               const std::vector<SpeakerConfig>& layout)
{
    if (!kApplyJsonIrGains) return;
    for (size_t i = 0; i < layout.size(); ++i)
    {
        const float irGainDb = layout[i].irGainDb;            // from layout JSON
        const float makeupDb = -irGainDb - kSourceHeadroomDb; // compensate + headroom
        conv.setSourceGainDb (i, makeupDb);
        // Example debug:
        // DBG("[gain] src=" << (int)i << " irGain_dB=" << irGainDb << " makeup_dB=" << makeupDb);
    }
}

// --- Small debug throttles for periodic logs (to avoid spamming) ---
static inline bool dbgEveryN (int n) noexcept
{
    static int counter = 0;
    return ((counter++) % n) == 0;
}
static inline bool dbgEveryN_pre (int n) noexcept
{
    static int counter = 0;
    return ((counter++) % n) == 0;
}
static inline bool dbgEveryN_stage1 (int n) noexcept
{
    static int counter = 0;
    return ((counter++) % n) == 0;
}
static inline bool dbgEveryN_post (int n) noexcept
{
    static int counter = 0;
    return ((counter++) % n) == 0;
}

// Flag that BRT feature-flags changed (applied safely in the audio thread)
static std::atomic<bool> gBrtFlagsDirty { false };
// True only when BRT has been fully prepared/rebuilt and is safe to use
static std::atomic<bool> gBrtReady { false };

} // end anonymous namespace

// ---- Minimal profiler (RT-friendly): accumulate ticks per stage ----
struct BlockTimer {
    juce::int64 start;
    BlockTimer() : start (juce::Time::getHighResolutionTicks()) {}
    static double toMicros (juce::int64 ticks) {
        return (1000000.0 * (double) ticks) / (double) juce::Time::getHighResolutionTicksPerSecond();
    }
};

// Helper: below −100 dB master gain, force exact silence
static inline float masterDbToLin (float dB) noexcept
{
    if (dB <= -100.0f) return 0.0f;
    return juce::Decibels::decibelsToGain (dB);
}

// Profiler accumulators (atomic to avoid locks in the audio thread)
static std::atomic<juce::int64> gT_stage1_ticks { 0 };
static std::atomic<juce::int64> gT_brt_ticks    { 0 };
static std::atomic<juce::int64> gT_hptf_ticks   { 0 };
static std::atomic<int>   gT_blocks       { 0 };
static std::atomic<int>   gT_brt_blocks   { 0 };
static std::atomic<int>   gLastReportedLatency { -1 };

//==============================================================================
// Processor: construct parameters, scan resources, and attach listeners
HAWBinauralLabV2AudioProcessor::HAWBinauralLabV2AudioProcessor()
#ifndef JucePlugin_PreferredChannelConfigurations
    : AudioProcessor (createBuses())
#endif
{
    // Build parameter choice lists by scanning resources on disk
    const auto hrtfDir     = BRTConfiguration::resolveHrtfDir();
    const auto hrtfList    = BRTConfiguration::scanHrtfDirectory (hrtfDir);
    const auto hrtfNames   = toNames (hrtfList);
    const auto layoutNames = scanLayoutNames();

    // Choice: HRTF
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterChoice>(
            "hrtf", "HRTF", hrtfNames, 0)))
        hrtfParam_ = dynamic_cast<juce::AudioParameterChoice*>(p);

    // Choice: Layout
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterChoice>(
            "layout", "Layout", layoutNames, 0)))
        layoutParam_ = dynamic_cast<juce::AudioParameterChoice*>(p);

    // Orientation: yaw/pitch/roll in degrees
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterFloat>(
            "yaw", "Listener Yaw", juce::NormalisableRange<float>(-180.0f, 180.0f, 0.1f), 0.0f)))
        yawParam_ = dynamic_cast<juce::AudioParameterFloat*>(p);
    
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterFloat>(
            "pitch", "Listener Pitch", juce::NormalisableRange<float> (-90.0f, 90.0f, 0.1f), 0.0f)))
        pitchParam_ = dynamic_cast<juce::AudioParameterFloat*>(p);

    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterFloat>(
            "roll",  "Listener Roll",  juce::NormalisableRange<float> (-90.0f, 90.0f, 0.1f), 0.0f)))
        rollParam_ = dynamic_cast<juce::AudioParameterFloat*>(p);
    
    // --- BRT feature switches (exposed as simple on/off) ---
    // Spatialization (default ON)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtSpatial", "BRT Spatialization", true)))
    {
        brtSpatialParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtSpatialParamValue_.store (brtSpatialParam_->get(), std::memory_order_relaxed);
    }

    // Interpolation (default OFF)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtInterp", "BRT Interpolation", false)))
    {
        brtInterpolationParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtInterpolationParamValue_.store (brtInterpolationParam_->get(), std::memory_order_relaxed);
    }

    // ITD simulation (default ON)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtITD", "BRT ITD Simulation", true)))
    {
        brtITDParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtITDParamValue_.store (brtITDParam_->get(), std::memory_order_relaxed);
    }

    // Parallax (default ON)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtParallax", "BRT Parallax", true)))
    {
        brtParallaxParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtParallaxParamValue_.store (brtParallaxParam_->get(), std::memory_order_relaxed);
    }

    // Nearfield (default ON until SOS is attached)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtNearfield", "BRT Nearfield", true)))
    {
        brtNearfieldParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtNearfieldParamValue_.store (brtNearfieldParam_->get(), std::memory_order_relaxed);
    }

   #if JUCE_DEBUG
    DBG("[BRT Flags:init] spatial=" << (int) brtSpatialParamValue_.load()
        << " interp="    << (int) brtInterpolationParamValue_.load()
        << " itd="       << (int) brtITDParamValue_.load()
        << " parallax="  << (int) brtParallaxParamValue_.load()
        << " nearfield=" << (int) brtNearfieldParamValue_.load());
   #endif
    
    // Full BRT bypass (quick stereo passthrough path)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "brtBypass", "BRT Pipeline Bypass", false)))
    {
        brtBypassParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        brtBypassParamValue_.store (brtBypassParam_->get() ? 1.0f : 0.0f, std::memory_order_relaxed);
    }
    
    // Stage-1 Room bypass (skip room convolution + delay)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "roomBypass", "Room Bypass", false)))
    {
        roomBypassParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        roomBypassParamValue_.store (roomBypassParam_->get() ? true : false, std::memory_order_relaxed);
    }
    
    // Relative propagation delay ON/OFF (default ON)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "addDelay", "Relative Delay", true)))
    {
        addDelayParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        addDelayParamValue_.store (addDelayParam_->get(), std::memory_order_relaxed);
    }
    
    // Master output gain in dB (−100..+30; UI clamps hard-silence at −100)
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterFloat>(
            "masterGainDb", "Master Gain (dB)",
            juce::NormalisableRange<float> (-100.0f, 30.0f, 0.01f),
            0.0f)))
    {
        masterGainDbParam_ = dynamic_cast<juce::AudioParameterFloat*>(p);
        masterGainDbValue_.store (masterGainDbParam_->get(), std::memory_order_relaxed);
    }
    
    // HpTF choice + bypass
    const auto hptfDir   = resolveHpTfDir();
    const auto hptfList  = scanHpTfDirectory (hptfDir);
    const auto hptfNames = toHpTfNames (hptfList);

    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterChoice>(
            "hptf", "HpTF", hptfNames, 0)))
        hptfParam_ = dynamic_cast<juce::AudioParameterChoice*>(p);
    
    if (auto* p = parameters_.createAndAddParameter (std::make_unique<juce::AudioParameterBool>(
            "hptfBypass", "HpTF Bypass", true))) // default bypass ON
    {
        hptfBypassParam_ = dynamic_cast<juce::AudioParameterBool*>(p);
        hptfBypassParamValue_.store (hptfBypassParam_->get(), std::memory_order_relaxed);
    }
    
    // Cache orientation values for the audio thread (lock-free reads)
    if (yawParam_   != nullptr) yawParamValue_.store   (yawParam_->get(),   std::memory_order_relaxed);
    if (pitchParam_ != nullptr) pitchParamValue_.store (pitchParam_->get(), std::memory_order_relaxed);
    if (rollParam_  != nullptr) rollParamValue_.store  (rollParam_->get(),  std::memory_order_relaxed);
    
    // Listen for parameter changes that require rebuilds or live updates
    if (hrtfParam_)           parameters_.addParameterListener ("hrtf", this);
    if (layoutParam_)         parameters_.addParameterListener ("layout", this);
    if (yawParam_)            parameters_.addParameterListener ("yaw", this);
    if (pitchParam_)          parameters_.addParameterListener ("pitch", this);
    if (rollParam_)           parameters_.addParameterListener ("roll",  this);
    if (brtSpatialParam_)     parameters_.addParameterListener ("brtSpatial", this);
    if (brtInterpolationParam_) parameters_.addParameterListener ("brtInterp", this);
    if (brtITDParam_)         parameters_.addParameterListener ("brtITD", this);
    if (brtParallaxParam_)    parameters_.addParameterListener ("brtParallax", this);
    if (brtNearfieldParam_)   parameters_.addParameterListener ("brtNearfield", this);
    if (brtBypassParam_)      parameters_.addParameterListener ("brtBypass", this);
    if (roomBypassParam_)     parameters_.addParameterListener ("roomBypass", this);
    if (hptfParam_)           parameters_.addParameterListener ("hptf", this);
    if (hptfBypassParam_)     parameters_.addParameterListener ("hptfBypass", this);
    if (addDelayParam_)       parameters_.addParameterListener ("addDelay", this);
    if (masterGainDbParam_)   parameters_.addParameterListener ("masterGainDb", this);

    // Safety: HRTF/Layout should exist or at least have a placeholder
    jassert (hrtfParam_ && layoutParam_);

    // ValueTree root for state recall
    parameters_.state = juce::ValueTree ("PARAMS");
    
    // Cache for BRT output used during rebuilds/hotswaps
    lastBrtStereo_.setSize (2, 0);
    lastBrtValid_ = false;
}

HAWBinauralLabV2AudioProcessor::~HAWBinauralLabV2AudioProcessor()
{
    // Remove all listeners to avoid callbacks after destruction
    if (hrtfParam_)           parameters_.removeParameterListener ("hrtf", this);
    if (layoutParam_)         parameters_.removeParameterListener ("layout", this);
    if (yawParam_)            parameters_.removeParameterListener ("yaw", this);
    if (pitchParam_)          parameters_.removeParameterListener ("pitch", this);
    if (rollParam_)           parameters_.removeParameterListener ("roll",  this);
    if (brtSpatialParam_)     parameters_.removeParameterListener ("brtSpatial", this);
    if (brtInterpolationParam_) parameters_.removeParameterListener ("brtInterp", this);
    if (brtITDParam_)         parameters_.removeParameterListener ("brtITD", this);
    if (brtParallaxParam_)    parameters_.removeParameterListener ("brtParallax", this);
    if (brtNearfieldParam_)   parameters_.removeParameterListener ("brtNearfield", this);
    if (brtBypassParam_)      parameters_.removeParameterListener ("brtBypass", this);
    if (roomBypassParam_)     parameters_.removeParameterListener ("roomBypass", this);
    if (hptfParam_)           parameters_.removeParameterListener ("hptf", this);
    if (hptfBypassParam_)     parameters_.removeParameterListener ("hptfBypass", this);
    if (addDelayParam_)       parameters_.removeParameterListener ("addDelay", this);
    if (masterGainDbParam_)   parameters_.removeParameterListener ("masterGainDb", this);
}

//==============================================================================
// Default to stereo buses; hosts can later propose wider layouts (VST3)
juce::AudioProcessor::BusesProperties HAWBinauralLabV2AudioProcessor::createBuses()
{
    return BusesProperties()
        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
        .withOutput ("Output", juce::AudioChannelSet::stereo(), true);
}

// Rebuilds DSP chain (IRs, relative delays, HpTF, BRT, latency) to reflect current layout/HRTF/settings.
void HAWBinauralLabV2AudioProcessor::rebuildBrtForCurrentParams()
{
    // Mark BRT as not ready until fully rebuilt
    gBrtReady.store(false, std::memory_order_release);

    // Rebuild only makes sense if playback parameters are valid
    if (lastSampleRate_ <= 0.0 || lastBlockSize_ <= 0)
        return;

    // --- Locate HRTF file based on selected parameter ---
    juce::File hrtfFile;
    if (hrtfParam_ != nullptr)
    {
        auto hrtfDir  = BRTConfiguration::resolveHrtfDir();
        auto hrtfs    = BRTConfiguration::scanHrtfDirectory (hrtfDir);
        const int idx = juce::jlimit (0, juce::jmax (0, hrtfs.size()-1), hrtfParam_->getIndex());
        if (hrtfDir.isDirectory() && hrtfs.size() > 0 && idx < hrtfs.size())
            hrtfFile = hrtfs[idx].file;
    }

    // --- Load and parse current layout JSON ---
    std::vector<SpeakerConfig> layoutCfg;
    if (layoutParam_ != nullptr)
    {
        auto layoutsDir = BRTConfiguration::resolveLayoutsDir();
        if (layoutsDir.isDirectory())
        {
            juce::Array<juce::File> layoutFiles;
            for (auto entry : juce::RangedDirectoryIterator (layoutsDir, false, "*.json", juce::File::findFiles))
                layoutFiles.add (entry.getFile());

            // Keep alphabetical order consistent with UI indices
            std::sort (layoutFiles.begin(), layoutFiles.end(),
                       [] (const juce::File& a, const juce::File& b) { return a.getFileName() < b.getFileName(); });

            const int idx = juce::jlimit (0, juce::jmax (0, layoutFiles.size()-1), layoutParam_->getIndex());
            if (layoutFiles.size() > 0 && idx < layoutFiles.size())
            {
                juce::String error;
                layoutCfg = BRTConfiguration::loadSpeakerConfigFromJson (layoutFiles[idx], &error);
                if (error.isNotEmpty()) DBG ("[Config] Layout JSON parse warning: " << error);
            }
        }
    }

    // Sort by host_channel to maintain mapping order
    currentLayout_ = sortByHostChannel (std::move (layoutCfg));
    const auto poses = BRTConfiguration::extractPoses (currentLayout_);

    // --- Stage 1: Rebuild the convolution engine for the new layout ---
    {
        juce::SpinLock::ScopedLockType lock (convLock_);
        const size_t S = currentLayout_.size();
        juce::dsp::ProcessSpec spec { lastSampleRate_, (juce::uint32) lastBlockSize_, 1 };

        convolution_.setNumSources (S);
        convolution_.prepare (spec);

        // Load new impulse responses for each source
        for (size_t i = 0; i < S; ++i)
        {
            const auto& sc = currentLayout_[i];
            if (sc.host_channel >= 0 && sc.irFile.existsAsFile())
            {
                convolution_.loadImpulseResponse (i, sc.irFile, false, false);
                LOGV("[conv] (rebuild) loaded IR for src=" << (int) i
                                                          << " file=" << sc.irFile.getFileName().toStdString());
            }
            else
            {
                LOGV("[conv] (rebuild) skip IR for src=" << (int) i << " (missing or invalid file)");
            }
        }

        // Apply gain compensation based on JSON values
        applyPerSourceMakeupGainsFromJson (convolution_, currentLayout_);

        // --- Compute propagation delays for all sources ---
        {
            const size_t S = poses.size();
            sourceDelays_.clear();
            delaySamples_.assign (S, 0.0f);

            // Helper to calculate distance from origin (listener)
            auto distFromPose = [] (const Common::CTransform& T) -> float
            {
                const auto& p = T.GetPosition();
                return std::sqrt (p.x * p.x + p.y * p.y + p.z * p.z);
            };

            std::vector<float> absDelays;
            absDelays.reserve (S);

            float minAbs = std::numeric_limits<float>::infinity();
            float maxAbs = 0.0f;

            // Convert physical distance to time delay (samples)
            for (size_t i = 0; i < S; ++i)
            {
                const float distM = distFromPose (poses[i]);
                const float dSamp = metersToSamples (distM, lastSampleRate_, speedOfSound_);
                absDelays.push_back (dSamp);
                minAbs = std::min (minAbs, dSamp);
                maxAbs = std::max (maxAbs, dSamp);
            }

            // Compute relative delays
            const float maxRelDelaySamples = std::max (0.0f, maxAbs - minAbs);
            const int   maxDelayBuffer     = (int) std::ceil (maxRelDelaySamples + 1024.0f);

            // Allocate and prepare per-source delay lines
            sourceDelays_.reserve (S);
            for (size_t i = 0; i < S; ++i)
            {
                sourceDelays_.emplace_back (maxDelayBuffer);
                sourceDelays_[i].prepare ({ lastSampleRate_, (juce::uint32) lastBlockSize_, 1 });
            }

            // Set each relative delay in samples
            for (size_t i = 0; i < S; ++i)
            {
                const float relSamp = std::max (0.0f, absDelays[i] - minAbs);
                delaySamples_[i]    = relSamp;
                sourceDelays_[i].setDelay (relSamp);

                const auto& sc = currentLayout_[i];
                LOGV("[delay] (rebuild) src=" << (int) i
                    << " id=" << sc.id
                    << " host_ch=" << sc.host_channel
                    << " rel_delay_samp=" << relSamp);
            }

            // Disable delay completely if "addDelay" is off
            if (! addDelayParamValue_.load(std::memory_order_relaxed))
            {
                for (size_t i = 0; i < sourceDelays_.size(); ++i)
                    sourceDelays_[i].setDelay (0.0f);

                std::fill (delaySamples_.begin(), delaySamples_.end(), 0.0f);
            }
        }

        // Update total plugin latency after convolution + delay stage
        {
            const int hptfLat = hptfBypassParamValue_.load (std::memory_order_relaxed)
                                  ? 0 : hptfConv_.getLatency();
            const int totalLatency = calcTotalLatencySamples (convolution_, delaySamples_) + hptfLat;
            setLatencySamples (totalLatency);
            LOGV("[latency] rebuild totalSamples=" << totalLatency);
        }

        // --- Stage 3: Rebuild the headphone transfer function (HpTF) convolution ---
        {
            juce::dsp::ProcessSpec spec { lastSampleRate_, (juce::uint32) lastBlockSize_, 2 };

            hptfConv_.reset();
            hptfConv_.prepare (spec);

            juce::File hptfFile;
            {
                const auto list = scanHpTfDirectory (resolveHpTfDir());
                if (hptfParam_ != nullptr && list.size() > 0)
                {
                    const int idx = juce::jlimit (0, list.size() - 1, hptfParam_->getIndex());
                    hptfFile = list[idx].file;
                }
            }

            // Load stereo IR if valid
            if (hptfFile.existsAsFile())
            {
                hptfConv_.loadImpulseResponse (hptfFile,
                                               juce::dsp::Convolution::Stereo::yes,
                                               juce::dsp::Convolution::Trim::yes,
                                               0,
                                               juce::dsp::Convolution::Normalise::yes);
                LOGV("[hptf] (rebuild) loaded " << hptfFile.getFileName().toStdString());
            }

            // Update total latency again after HpTF stage
            const int hptfLat = hptfBypassParamValue_.load (std::memory_order_relaxed)
                                  ? 0 : hptfConv_.getLatency();
            const int totalLatency = calcTotalLatencySamples (convolution_, delaySamples_) + hptfLat;
            setLatencySamples (totalLatency);
            LOGV("[latency] rebuild totalSamples=" << totalLatency);
        }
    }

    // Resize internal buffers according to current layout
    ensureProcessBuffers_ ((int) currentLayout_.size(), lastBlockSize_);

    // Clear cached output
    lastBrtStereo_.setSize (2, lastBlockSize_, false, false, true);
    lastBrtStereo_.clear();
    lastBrtValid_ = false;

    // --- Stage 2: Configure and prepare the BRT pipeline ---
    brtCfg_ = BRTConfiguration::makeConfig (lastSampleRate_, hrtfFile, poses, false);

    {
        const juce::ScopedLock sl (brtLock_);
        brt_.prepare (lastSampleRate_, lastBlockSize_, brtCfg_);
        brt_.setNumSources ((int) poses.size());
        brt_.setSpeakerLayout (poses);

        // Apply listener rotation (yaw, pitch, roll)
        Common::CTransform listenerT;
        const float yawInit   = (yawParam_   ? yawParam_->get()   : 0.0f);
        const float pitchInit = (pitchParam_ ? pitchParam_->get() : 0.0f);
        const float rollInit  = (rollParam_  ? rollParam_->get()  : 0.0f);
        applyListenerYaw   (listenerT, yawInit);
        applyListenerPitch (listenerT, pitchInit);
        applyListenerRoll  (listenerT, rollInit);

        brt_.setListenerTransform (listenerT);

        // Cache orientation values for consistency
        if (yawParam_)   { lastYawApplied_.store   (yawInit,   std::memory_order_relaxed); yawParamValue_.store   (yawInit,   std::memory_order_relaxed); }
        if (pitchParam_) { lastPitchApplied_.store (pitchInit, std::memory_order_relaxed); pitchParamValue_.store (pitchInit, std::memory_order_relaxed); }
        if (rollParam_)  { lastRollApplied_.store  (rollInit,  std::memory_order_relaxed); rollParamValue_.store  (rollInit,  std::memory_order_relaxed); }

        // Apply all BRT feature toggles
        brt_.setSpatializationEnabled (brtSpatialParamValue_.load (std::memory_order_relaxed));
        brt_.setInterpolationEnabled  (brtInterpolationParamValue_.load  (std::memory_order_relaxed));
        brt_.setITDEnabled            (brtITDParamValue_.load     (std::memory_order_relaxed));
        brt_.setParallaxEnabled       (brtParallaxParamValue_.load(std::memory_order_relaxed));
        brt_.setNearfieldEnabled      (brtNearfieldParamValue_.load(std::memory_order_relaxed));
    }

    // Log rebuild result for debugging
    DBG("[proc] rebuildBrtForCurrentParams: sr=" << lastSampleRate_
        << " bs=" << lastBlockSize_
        << " S=" << (int) poses.size()
        << " hrtf=" << hrtfFile.getFileName().toStdString());

    // Mark ready for processing
    gBrtReady.store (true, std::memory_order_release);
}

// Reloads the stereo HpTF convolver after a GUI/parameter change.
// Rebuilds its spec, (re)loads the selected HpTF file, and refreshes reported latency.
void HAWBinauralLabV2AudioProcessor::reloadHpTfConvolver_()
{
    // Only meaningful when we have a valid rate and blocksize
    if (lastSampleRate_ <= 0.0 || lastBlockSize_ <= 0)
        return;

    // Prepare a stereo spec for the HpTF convolver
    juce::dsp::ProcessSpec spec { lastSampleRate_, (juce::uint32) lastBlockSize_, 2 };

    // Recreate and prepare the convolver
    hptfConv_.reset();
    hptfConv_.prepare (spec);

    // Resolve the HpTF file from the parameter choice
    juce::File hptfFile;
    {
        const auto list = scanHpTfDirectory (resolveHpTfDir());
        if (hptfParam_ != nullptr && list.size() > 0)
        {
            const int idx = juce::jlimit (0, list.size() - 1, hptfParam_->getIndex());
            hptfFile = list[idx].file;
        }
    }

    // Load the selected stereo IR (trim and normalise are safe defaults here)
    if (hptfFile.existsAsFile())
    {
        hptfConv_.loadImpulseResponse (hptfFile,
                                       juce::dsp::Convolution::Stereo::yes,
                                       juce::dsp::Convolution::Trim::yes,
                                       /*size*/ 0,
                                       juce::dsp::Convolution::Normalise::yes);
        LOGV("[hptf] hot-swap " << hptfFile.getFileName().toStdString());
    }
    else
    {
        LOGV("[hptf] hot-swap: no valid file (keine Änderung)");
    }

    // Update total reported latency: (Stage1 conv + max relative delay) + HpTF (if active)
    const int hptfLat = hptfBypassParamValue_.load (std::memory_order_relaxed) ? 0
                                                                               : hptfConv_.getLatency();
    const int totalLatency = calcTotalLatencySamples (convolution_, delaySamples_) + hptfLat;
    setLatencySamples (totalLatency);
}

// Ensures internal process buffers have the right channel count and block length.
// Avoids reallocations in the audio thread where possible.
void HAWBinauralLabV2AudioProcessor::ensureProcessBuffers_ (int numSources, int numSamples)
{
    const int S = juce::jmax (1, numSources);

    if (brtInBuf_.getNumChannels() != S || brtInBuf_.getNumSamples() != numSamples)
        brtInBuf_.setSize (S, numSamples, /*keepContent*/false, /*clearExtra*/false, /*avoidRealloc*/true);

    if (brtOutStereo_.getNumChannels() != 2 || brtOutStereo_.getNumSamples() != numSamples)
        brtOutStereo_.setSize (2, numSamples, /*keepContent*/false, /*clearExtra*/false, /*avoidRealloc*/true);
}

// Central parameter callback (non-RT work is deferred via asyncUpdate).
// Only cheap, lock-free stores are done here; heavy work is triggered asynchronously.
void HAWBinauralLabV2AudioProcessor::parameterChanged (const juce::String& paramID, float newValue)
{
    // Live orientation (no rebuild)
    if (paramID == "yaw")
    {
        yawParamValue_.store (newValue, std::memory_order_relaxed);
        return;
    }
    if (paramID == "pitch")
    {
        pitchParamValue_.store (newValue, std::memory_order_relaxed);
        return;
    }
    if (paramID == "roll")
    {
        rollParamValue_.store (newValue, std::memory_order_relaxed);
        return;
    }

    // Layout/HRTF changes require a full rebuild (done off the audio thread)
    if (paramID == "hrtf" || paramID == "layout")
    {
        gBrtReady.store (false, std::memory_order_relaxed);
        reconfigPending_.store (true, std::memory_order_relaxed);
        triggerAsyncUpdate();
    }
    
    // Hard BRT bypass flag (read in processBlock)
    if (paramID == "brtBypass")
    {
        brtBypassParamValue_.store (newValue, std::memory_order_relaxed);
        return;
    }
    
    // Stage-1 room bypass flag
    if (paramID == "roomBypass")
    {
        roomBypassParamValue_.store (newValue >= 0.5f, std::memory_order_relaxed);
        return;
    }
    
    // Enable/disable relative propagation delay; latency may change
    if (paramID == "addDelay")
    {
        const bool on = (newValue >= 0.5f);
        addDelayParamValue_.store (on, std::memory_order_relaxed);
        triggerAsyncUpdate(); // recompute reported latency
        return;
    }
    
    // HpTF file change (hot-swap only that stage)
    if (paramID == "hptf")
    {
        hptfReloadPending_.store (true, std::memory_order_relaxed);
        triggerAsyncUpdate();
        return;
    }
    // HpTF bypass toggled → latency may change
    else if (paramID == "hptfBypass")
    {
        const bool on = (newValue >= 0.5f);
        hptfBypassParamValue_.store (on, std::memory_order_relaxed);
        triggerAsyncUpdate();
        return;
    }
    
    // Master output gain; smooth unless crossing the hard-silence floor
    if (paramID == "masterGainDb")
    {
        masterGainDbValue_.store (newValue, std::memory_order_relaxed);

        const float target = masterDbToLin (newValue);
        if (newValue <= -100.0f || masterGainLin_.getCurrentValue() == 0.0f)
            masterGainLin_.setCurrentAndTargetValue (target); // jump in/out of absolute silence
        else
            masterGainLin_.setTargetValue (target);

        return;
    }
    
    // Live BRT feature flags: store atomically, mark dirty for a cheap update in processBlock
    auto markFlag = [] (bool on, std::atomic<bool>& cache) {
        cache.store (on, std::memory_order_relaxed);
        gBrtFlagsDirty.store (true, std::memory_order_release);
    };

    if (paramID == "brtSpatial")   { markFlag (newValue >= 0.5f, brtSpatialParamValue_);   return; }
    if (paramID == "brtInterp")    { markFlag (newValue >= 0.5f, brtInterpolationParamValue_); return; }
    if (paramID == "brtITD")       { markFlag (newValue >= 0.5f, brtITDParamValue_);       return; }
    if (paramID == "brtParallax")  { markFlag (newValue >= 0.5f, brtParallaxParamValue_);  return; }
    if (paramID == "brtNearfield") { markFlag (newValue >= 0.5f, brtNearfieldParamValue_); return; }
}

// Runs on the message thread after triggerAsyncUpdate().
// Performs rebuilds and latency updates safely outside the audio callback.
void HAWBinauralLabV2AudioProcessor::handleAsyncUpdate()
{
    // Full rebuild requested (layout/HRTF/etc.)
    if (reconfigPending_.exchange(false))
        rebuildBrtForCurrentParams();

    // Only HpTF changed → hot-swap that stage
    if (hptfReloadPending_.exchange(false))
        reloadHpTfConvolver_();
    
    // Keep host-reported latency in sync with current bypass/delay state
    const int hptfLat = hptfBypassParamValue_.load (std::memory_order_relaxed) ? 0
                                                                               : hptfConv_.getLatency();

    int convLat = convolution_.getLatencySamples();
    int propLat = 0;
    if (addDelayParamValue_.load(std::memory_order_relaxed))
    {
        float maxProp = 0.0f;
        for (float d : delaySamples_)
            if (d > maxProp) maxProp = d;
        propLat = (int) std::ceil (maxProp);
    }

    const int totalLatency = convLat + propLat + hptfLat;
    if (gLastReportedLatency.exchange(totalLatency) != totalLatency)
        setLatencySamples (totalLatency);
    
    // Throttled profiler print (non-RT)
    if (gT_blocks.load (std::memory_order_relaxed) >= 200)
    {
        const int blocks     = gT_blocks.exchange (0, std::memory_order_relaxed);
        const int brtBlocks  = gT_brt_blocks.exchange (0, std::memory_order_relaxed);

        const double us1 = BlockTimer::toMicros (gT_stage1_ticks.exchange (0, std::memory_order_relaxed)) / juce::jmax (1, blocks);
        const double us2 = BlockTimer::toMicros (gT_brt_ticks   .exchange (0, std::memory_order_relaxed)) / juce::jmax (1, brtBlocks);
        const double us3 = BlockTimer::toMicros (gT_hptf_ticks  .exchange (0, std::memory_order_relaxed)) / juce::jmax (1, blocks);

        DBG("[prof] avg per block (us)  stage1=" << us1 << "  brt=" << us2 << "  hptf=" << us3);
    }
}

const juce::String HAWBinauralLabV2AudioProcessor::getName() const
{
    return JucePlugin_Name;
}

bool HAWBinauralLabV2AudioProcessor::acceptsMidi() const
{
   #if JucePlugin_WantsMidiInput
    return true;
   #else
    return false;
   #endif
}

bool HAWBinauralLabV2AudioProcessor::producesMidi() const
{
   #if JucePlugin_ProducesMidiOutput
    return true;
   #else
    return false;
   #endif
}

bool HAWBinauralLabV2AudioProcessor::isMidiEffect() const
{
   #if JucePlugin_IsMidiEffect
    return true;
   #else
    return false;
   #endif
}

double HAWBinauralLabV2AudioProcessor::getTailLengthSeconds() const
{
    return 0.0; // no plugin-generated tail reported to the host
}

int HAWBinauralLabV2AudioProcessor::getNumPrograms()
{
    return 1;   // required by some hosts (no real programs are used)
}

int HAWBinauralLabV2AudioProcessor::getCurrentProgram()
{
    return 0;
}

void HAWBinauralLabV2AudioProcessor::setCurrentProgram (int)
{
}

const juce::String HAWBinauralLabV2AudioProcessor::getProgramName (int)
{
    return {};
}

void HAWBinauralLabV2AudioProcessor::changeProgramName (int, const juce::String&)
{
}

//==============================================================================
// Called by the host to (re)initialise the processor with a given rate/blocksize.
// Rebuilds Stage-1 (room IRs + relative delays), Stage-3 (HpTF), and the BRT stage.
void HAWBinauralLabV2AudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    lastSampleRate_ = sampleRate;
    lastBlockSize_  = samplesPerBlock;
    
    // --- Resolve current HRTF file from the parameter choice ---
    juce::File hrtfFile;
    if (hrtfParam_ != nullptr)
    {
        const auto hrtfDir  = BRTConfiguration::resolveHrtfDir();
        const auto hrtfs    = BRTConfiguration::scanHrtfDirectory (hrtfDir);
        const int  idx      = juce::jlimit (0, juce::jmax (0, hrtfs.size() - 1), hrtfParam_->getIndex());
        if (hrtfDir.isDirectory() && hrtfs.size() > 0 && idx < hrtfs.size())
            hrtfFile = hrtfs[(int) idx].file;
    }

    // --- Load current layout JSON (poses + IR files) ---
    std::vector<SpeakerConfig> layoutCfg;
    if (layoutParam_ != nullptr)
    {
        const auto layoutsDir = BRTConfiguration::resolveLayoutsDir();
        if (layoutsDir.isDirectory())
        {
            juce::Array<juce::File> layoutFiles;
            for (auto entry : juce::RangedDirectoryIterator (layoutsDir, false, "*.json", juce::File::findFiles))
                layoutFiles.add (entry.getFile());

            // Keep a stable alphabetical order to match parameter indices
            std::sort (layoutFiles.begin(), layoutFiles.end(),
                       [] (const juce::File& a, const juce::File& b) { return a.getFileName() < b.getFileName(); });

            const int idx = juce::jlimit (0, juce::jmax (0, layoutFiles.size() - 1), layoutParam_->getIndex());
            if (layoutFiles.size() > 0 && idx < layoutFiles.size())
            {
                juce::String error;
                layoutCfg = BRTConfiguration::loadSpeakerConfigFromJson (layoutFiles[(int) idx], &error);
                if (error.isNotEmpty()) DBG ("[Config] Layout JSON parse warning: " << error);
            }
        }
    }

    // Sort sources by host_channel so mapping is a simple index lookup later
    currentLayout_ = sortByHostChannel (std::move (layoutCfg));
    const auto poses = BRTConfiguration::extractPoses (currentLayout_);
    
    // --- Stage 1: Convolution (mono IRs) + per-source relative propagation delay ---
    {
        juce::SpinLock::ScopedLockType lock (convLock_); // protect convolution_/delays
        const size_t S = currentLayout_.size();
        juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) samplesPerBlock, 1 };

        // Set number of sources and prepare the convolution engine
        convolution_.setNumSources (S);
        convolution_.prepare (spec);

        // Load each source IR by layout order (already sorted by host_channel)
        for (size_t i = 0; i < S; ++i)
        {
            const auto& sc = currentLayout_[i];
            if (sc.host_channel >= 0 && sc.irFile.existsAsFile())
            {
                // No trim/normalise (we manage gains and latency externally)
                convolution_.loadImpulseResponse (i, sc.irFile, /*trim*/ false, /*normalise*/ false);
                LOGV("[conv] loaded IR for src=" << (int) i
                                                << " file=" << sc.irFile.getFileName().toStdString());
            }
            else
            {
                LOGV("[conv] skip IR for src=" << (int) i << " (missing or invalid file)");
            }
        }
        
        // Apply JSON-based makeup gains (keeps relative IR differences but sets headroom)
        applyPerSourceMakeupGainsFromJson (convolution_, currentLayout_);
        
        // Compute RELATIVE delays: each source is delayed against the nearest source
        {
            const size_t S = poses.size();

            sourceDelays_.clear();
            delaySamples_.assign (S, 0.0f);

            auto distFromPose = [] (const Common::CTransform& T) -> float
            {
                const auto& p = T.GetPosition();
                return std::sqrt (p.x * p.x + p.y * p.y + p.z * p.z); // meters
            };

            // Absolute delays (in samples) per source
            std::vector<float> absDelays;
            absDelays.reserve (S);

            float minAbs = std::numeric_limits<float>::infinity();
            float maxAbs = 0.0f;

            for (size_t i = 0; i < S; ++i)
            {
                const float distM = distFromPose (poses[i]);
                const float dSamp = metersToSamples (distM, sampleRate, speedOfSound_);
                absDelays.push_back (dSamp);
                minAbs = std::min (minAbs, dSamp);
                maxAbs = std::max (maxAbs, dSamp);
            }

            // Allocate delay lines with enough headroom for the largest relative offset
            const float maxRelDelaySamples = std::max (0.0f, maxAbs - minAbs);
            const int   maxDelayBuffer     = (int) std::ceil (maxRelDelaySamples + 1024.0f);

            sourceDelays_.reserve (S);
            for (size_t i = 0; i < S; ++i)
            {
                sourceDelays_.emplace_back (maxDelayBuffer);
                sourceDelays_.back().prepare ({ sampleRate, (juce::uint32) samplesPerBlock, 1 });
            }

            // Set each source’s RELATIVE delay (against the minimum absolute delay)
            for (size_t i = 0; i < S; ++i)
            {
                const float relSamp = std::max (0.0f, absDelays[i] - minAbs);
                delaySamples_[i]    = relSamp;                // cached for latency reporting
                sourceDelays_[i].setDelay (relSamp);

                const auto& sc = currentLayout_[i];
                LOGV("[delay] (prepare) src=" << (int) i
                    << " id=" << sc.id
                    << " host_ch=" << sc.host_channel
                    << " rel_delay_samp=" << relSamp);
            }

            // If the global delay toggle is OFF, disable all delays
            if (! addDelayParamValue_.load(std::memory_order_relaxed))
            {
                for (size_t i = 0; i < sourceDelays_.size(); ++i)
                    sourceDelays_[i].setDelay (0.0f);

                std::fill (delaySamples_.begin(), delaySamples_.end(), 0.0f);
            }
        }
        
        // --- Stage 3: HpTF (stereo) convolver setup ---
        {
            juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) samplesPerBlock, 2 };

            hptfConv_.reset();
            hptfConv_.prepare (spec);

            juce::File hptfFile;
            {
                const auto list = scanHpTfDirectory (resolveHpTfDir());
                if (hptfParam_ != nullptr && list.size() > 0)
                {
                    const int idx = juce::jlimit (0, list.size() - 1, hptfParam_->getIndex());
                    hptfFile = list[idx].file;
                }
            }

            // Load stereo HpTF IR if present
            if (hptfFile.existsAsFile())
            {
                hptfConv_.loadImpulseResponse (hptfFile,
                                               juce::dsp::Convolution::Stereo::yes,
                                               juce::dsp::Convolution::Trim::yes,
                                               /*size*/ 0,  // keep full IR length
                                               juce::dsp::Convolution::Normalise::yes);
                LOGV("[hptf] loaded " << hptfFile.getFileName().toStdString());
            }

            // Update latency: (Stage-1 conv + max relative delay) + HpTF (if active)
            const int hptfLat = hptfBypassParamValue_.load (std::memory_order_relaxed) ? 0
                                                                                       : hptfConv_.getLatency();
            const int totalLatency = calcTotalLatencySamples (convolution_, delaySamples_) + hptfLat;
            setLatencySamples (totalLatency);
            LOGV("[latency] prepare totalSamples=" << totalLatency);
        }
    }
    
    // Optional pose sanity log
    if (! poses.empty())
    {
        const auto& p = poses[0].GetPosition();
        LOGV("[pose0] x=" << p.x << " y=" << p.y << " z=" << p.z);
    }

    // --- Stage 2: Build BRT configuration from current HRTF + poses ---
    brtCfg_ = BRTConfiguration::makeConfig (sampleRate, hrtfFile, poses, /*enableNearfield*/ false);

    // Prepare and configure the BRT pipeline (short critical section)
    {
        const juce::ScopedLock sl (brtLock_);
        brt_.prepare (sampleRate, samplesPerBlock, brtCfg_);
        brt_.setNumSources ((int) poses.size());
        brt_.setSpeakerLayout (poses);

        // Warm up: process silence once to settle internal buffers
        {
            juce::AudioBuffer<float> seedIn ((int) currentLayout_.size(), lastBlockSize_);
            juce::AudioBuffer<float> seedOut (2, lastBlockSize_);
            seedIn.clear(); seedOut.clear();
            brt_.process (seedIn, seedOut);
        }
        
        // Apply initial listener orientation (yaw/pitch/roll)
        Common::CTransform listenerT; // identity at origin
        const float yawInit   = (yawParam_   ? yawParam_->get()   : 0.0f);
        const float pitchInit = (pitchParam_ ? pitchParam_->get() : 0.0f);
        const float rollInit  = (rollParam_  ? rollParam_->get()  : 0.0f);
        applyListenerYaw   (listenerT, yawInit);
        applyListenerPitch (listenerT, pitchInit);
        applyListenerRoll  (listenerT, rollInit);

        brt_.setListenerTransform (listenerT);
        if (yawParam_)   lastYawApplied_.store   (yawInit,   std::memory_order_relaxed);
        if (pitchParam_) lastPitchApplied_.store (pitchInit, std::memory_order_relaxed);
        if (rollParam_)  lastRollApplied_.store  (rollInit,  std::memory_order_relaxed);

        LOGV("[yaw:init] applied deg=" << (yawParam_ ? yawParam_->get() : 0.0f));
        
        // Apply live BRT feature toggles
        brt_.setSpatializationEnabled (brtSpatialParamValue_.load (std::memory_order_relaxed));
        brt_.setInterpolationEnabled  (brtInterpolationParamValue_.load  (std::memory_order_relaxed));
        brt_.setITDEnabled            (brtITDParamValue_.load     (std::memory_order_relaxed));
        brt_.setParallaxEnabled       (brtParallaxParamValue_.load (std::memory_order_relaxed));
        brt_.setNearfieldEnabled      (brtNearfieldParamValue_.load(std::memory_order_relaxed));
        
        LOGV("[BRT Flags:prepare] spatial=" << (int) brtSpatialParamValue_.load()
            << " interp="    << (int) brtInterpolationParamValue_.load()
            << " itd="       << (int) brtITDParamValue_.load()
            << " parallax="  << (int) brtParallaxParamValue_.load()
            << " nearfield=" << (int) brtNearfieldParamValue_.load());
    }

    // Debug summary of the prepared state
    DBG ("[proc] prepareToPlay ok: sr=" << sampleRate
         << " bs=" << samplesPerBlock
         << " inCh=" << getTotalNumInputChannels()
         << " outCh=" << getTotalNumOutputChannels()
         << " S="  << (int) poses.size()
         << " hrtf=" << hrtfFile.getFileName().toStdString());
    
    // Pre-allocate per-block working buffers (no heap allocs in processBlock)
    ensureProcessBuffers_ ((int) currentLayout_.size(), samplesPerBlock);
    
    // Reset cached BRT output used during rebuilds/HotSwap windows
    lastBrtStereo_.setSize (2, samplesPerBlock);
    lastBrtStereo_.clear();
    lastBrtValid_ = false;

    // Stages are ready for processing
    gBrtReady.store (true, std::memory_order_release);
    
    // Master gain smoothing (20 ms) and initial value
    masterGainLin_.reset (sampleRate, 0.020);
    masterGainLin_.setCurrentAndTargetValue (
        masterDbToLin (masterGainDbValue_.load (std::memory_order_relaxed)));
}

// Releases audio resources when playback stops or the plugin unloads.
// Also clears cached sample-rate/block-size markers.
void HAWBinauralLabV2AudioProcessor::releaseResources()
{
    lastBlockSize_  = 0;
    lastSampleRate_ = 0.0;
}

#ifndef JucePlugin_PreferredChannelConfigurations
// Validates host-proposed I/O layouts.
// Accept silent input (disabled) with disabled/stereo out,
// otherwise allow 1..64 in, and either N-out==N-in or stereo out.
bool HAWBinauralLabV2AudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
  #if JucePlugin_IsMidiEffect
    juce::ignoreUnused (layouts);
    return true;
  #else
    const auto in  = layouts.getMainInputChannelSet();
    const auto out = layouts.getMainOutputChannelSet();

    // If input is disabled, accept disabled output or stereo output.
    if (in == juce::AudioChannelSet::disabled())
        return out == juce::AudioChannelSet::disabled() || out.size() == 2;

    const int nIn  = in.size();
    const int nOut = out.size();

    // Limit to a practical multichannel range.
    if (nIn < 1 || nIn > 64) return false;

    // Match channel counts, or permit stereo-downmix on the output.
    return (nOut == nIn) || (nOut == 2);
  #endif
}
#endif

//==============================================================================
// Main audio callback (runs on the real-time thread).
// Pipeline per block:
//   1) Copy host input to a scratch buffer (never modify the host buffer directly).
//   2) Apply live head orientation (yaw/pitch/roll).
//   3) (If needed) re-prepare stages when blocksize changes.
//   4) Stage-1: per-source mono IR + optional relative delay (if not bypassed).
//   5) Handle rebuild/hot-swap windows using a cached stereo output.
//   6) If BRT bypassed: route/optionally HpTF, then master gain and write out.
//   7) Else: run BRT → optional HpTF → stage makeups → master gain → write out.
void HAWBinauralLabV2AudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    // Host inputs vs. current layout size.
    const int numIn  = buffer.getNumChannels();
    const int numLay = (int) currentLayout_.size();
    
    // Throttle a warning if the host provides fewer channels than the layout expects.
    static int lastWarnSize = -1;
    static std::atomic<bool> warned { false };
    if (lastWarnSize != numLay) { warned.store(false); lastWarnSize = numLay; }

    // Ensure internal work buffers match current S (sources) and N (samples).
    ensureProcessBuffers_ (numLay, buffer.getNumSamples());
    
    const int N = buffer.getNumSamples();

#if JUCE_DEBUG
{
    // Log when host I/O or layout source count changes (helps diagnose routing).
    static int lastNumIn = -1, lastNumLay = -1;
    const int numInNow  = buffer.getNumChannels();
    const int numLayNow = (int) currentLayout_.size();
    if (numInNow != lastNumIn || numLayNow != lastNumLay)
    {
        DBG("[pins] hostIn=" << numInNow << "  layoutSources=" << numLayNow);
        lastNumIn = numInNow; lastNumLay = numLayNow;
    }
}
#endif
    
    // Keep an untouched copy of the host input for Stage-1 and bypass paths.
    if (hostInScratch_.getNumChannels() != numIn || hostInScratch_.getNumSamples() != N)
        hostInScratch_.setSize (numIn, N, /*keep*/false, /*clearExtra*/false, /*avoidRealloc*/ true);

    for (int ch = 0; ch < numIn; ++ch)
        hostInScratch_.copyFrom (ch, 0, buffer, ch, 0, N);
    
    if (numIn < numLay)
    {
        if (!warned.exchange(true))
            DBG("[warn] Host liefert weniger Kanaele als im Layout erwartet: in="
                << numIn << " layout=" << numLay
                << "  -> BRT-Eingang koennte unvollstaendig sein.");
    }
    
    // 1) Live listener orientation update (cheap, lock very briefly).
    {
        const float yawNow   = yawParamValue_.load   (std::memory_order_relaxed);
        const float pitchNow = pitchParamValue_.load (std::memory_order_relaxed);
        const float rollNow  = rollParamValue_.load  (std::memory_order_relaxed);

        const float yawLast   = lastYawApplied_.load   (std::memory_order_relaxed);
        const float pitchLast = lastPitchApplied_.load (std::memory_order_relaxed);
        const float rollLast  = lastRollApplied_.load  (std::memory_order_relaxed);

        if (!juce::approximatelyEqual (yawNow, yawLast) ||
            !juce::approximatelyEqual (pitchNow, pitchLast) ||
            !juce::approximatelyEqual (rollNow, rollLast))
        {
            Common::CTransform T; // identity
            applyListenerYaw   (T, yawNow);
            applyListenerPitch (T, pitchNow);
            applyListenerRoll  (T, rollNow);
            const juce::ScopedLock sl (brtLock_);
            brt_.setListenerTransform (T);
            lastYawApplied_.store   (yawNow,   std::memory_order_relaxed);
            lastPitchApplied_.store (pitchNow, std::memory_order_relaxed);
            lastRollApplied_.store  (rollNow,  std::memory_order_relaxed);
        }
    }

    // 2) If the host changed the block size, re-prepare convolution/delays/HpTF.
    if (buffer.getNumSamples() != lastBlockSize_)
    {
        lastBlockSize_ = buffer.getNumSamples();
        juce::dsp::ProcessSpec spec { lastSampleRate_, (juce::uint32) lastBlockSize_, 1 };

        juce::SpinLock::ScopedLockType lock (convLock_);
        convolution_.setNumSources (currentLayout_.size());
        convolution_.prepare (spec);
        for (auto& dl : sourceDelays_)
            dl.prepare (spec);

        // HpTF (stereo) as well.
        juce::dsp::ProcessSpec spec2 { lastSampleRate_, (juce::uint32) lastBlockSize_, 2 };
        hptfConv_.prepare (spec2);
    }

    // 3) Stage-1: mono IR per source + optional relative delay (unless bypassed).
    {
        BlockTimer tStage1;
        if (! roomBypassParamValue_.load (std::memory_order_relaxed))
        {
            juce::SpinLock::ScopedLockType lock (convLock_); // one short lock per block
            const int numHostCh = buffer.getNumChannels();
            const int S = (int) currentLayout_.size();

            juce::dsp::AudioBlock<float> block (hostInScratch_);

            for (int i = 0; i < S; ++i)
            {
                const int srcCh = currentLayout_[(size_t)i].host_channel; // layout mapping
                if (srcCh < 0 || srcCh >= numHostCh)
                    continue;

                auto monoBlock = block.getSingleChannelBlock (srcCh);

                // Convolve in-place with the i-th source IR.
                convolution_.processSourceInPlace ((size_t) i, monoBlock);

                // Apply relative delay if enabled.
                if (addDelayParamValue_.load(std::memory_order_relaxed))
                {
                    if ((size_t) i < sourceDelays_.size())
                    {
                        juce::dsp::ProcessContextReplacing<float> ctx (monoBlock);
                        sourceDelays_[(size_t) i].process (ctx);
                    }
                }
            }

            // Optional stage-1 makeup (applied only on channels actually used).
            const float roomGain = dBtoLin (kRoomMakeup_dB);
            for (int i = 0; i < S; ++i)
            {
                const int srcCh = currentLayout_[(size_t)i].host_channel;
                if (srcCh >= 0 && srcCh < numHostCh)
                    hostInScratch_.applyGain (srcCh, 0, hostInScratch_.getNumSamples(), roomGain);
            }

            gT_stage1_ticks.fetch_add (juce::Time::getHighResolutionTicks() - tStage1.start, std::memory_order_relaxed);
        }
        else
        {
            // Room bypass: do nothing (hostInScratch_ already holds the clean input).
        }
    }
    
    // 4) If a rebuild/hot-swap is pending or BRT not ready, output cached stereo (or silence).
    if (reconfigPending_.load (std::memory_order_relaxed) ||
        hptfReloadPending_.load (std::memory_order_relaxed) ||
        ! gBrtReady.load (std::memory_order_acquire))
    {
        if (lastBrtValid_)
        {
            // Match buffer length and copy the cached stereo.
            if (lastBrtStereo_.getNumSamples() != buffer.getNumSamples())
                lastBrtStereo_.setSize (2, buffer.getNumSamples(), true, false, true);

            // Apply master gain on a copy to keep the cache neutral.
            juce::AudioBuffer<float> tmp (2, lastBrtStereo_.getNumSamples());
            tmp.copyFrom (0, 0, lastBrtStereo_, 0, 0, tmp.getNumSamples());
            tmp.copyFrom (1, 0, lastBrtStereo_, 1, 0, tmp.getNumSamples());

            {
                auto* l = tmp.getWritePointer (0);
                auto* r = tmp.getWritePointer (1);
                const int N = tmp.getNumSamples();
                if (! masterGainLin_.isSmoothing())
                {
                    const float g = masterGainLin_.getCurrentValue();
                    juce::FloatVectorOperations::multiply (l, g, N);
                    juce::FloatVectorOperations::multiply (r, g, N);
                }
                else
                {
                    for (int n = 0; n < N; ++n)
                    {
                        const float g = masterGainLin_.getNextValue();
                        l[n] *= g; r[n] *= g;
                    }
                }
            }
            writeStereoToAllTrackChans (buffer, tmp);
        }
        else
        {
            // No cache: output silence (still apply master gain path for consistency).
            brtOutStereo_.setSize (2, buffer.getNumSamples(), false, false, true);
            brtOutStereo_.clear();

            auto* l = brtOutStereo_.getWritePointer (0);
            auto* r = brtOutStereo_.getWritePointer (1);
            const int N = brtOutStereo_.getNumSamples();
            if (! masterGainLin_.isSmoothing())
            {
                const float g = masterGainLin_.getCurrentValue();
                juce::FloatVectorOperations::multiply (l, g, N);
                juce::FloatVectorOperations::multiply (r, g, N);
            }
            else
            {
                for (int n = 0; n < N; ++n)
                {
                    const float g = masterGainLin_.getNextValue();
                    l[n] *= g; r[n] *= g;
                }
            }

            writeStereoToAllTrackChans (buffer, brtOutStereo_);
        }

        const int prevBlocks0 = gT_blocks.fetch_add (1, std::memory_order_relaxed);
        if (((prevBlocks0 + 1) % 200) == 0) triggerAsyncUpdate();
        return;
    }
    
    // 5) Full BRT bypass path: build stereo directly from inputs, optional HpTF, then master gain.
    if (brtBypassParamValue_.load(std::memory_order_relaxed) > 0.5f)
    {
        auto& outStereo = brtOutStereo_;
        const int N = buffer.getNumSamples();
        if (outStereo.getNumSamples() != N)
            outStereo.setSize (2, N, false, false, true);
        outStereo.clear();

        const int inCh = buffer.getNumChannels();
        const int numLay = (int) currentLayout_.size();

        if (numLay == 1)
        {
            // Mono layout: duplicate selected source channel to L/R.
            const int srcCh = currentLayout_[0].host_channel;
            if (srcCh >= 0 && srcCh < inCh)
            {
                outStereo.copyFrom (0, 0, hostInScratch_, srcCh, 0, N);
                outStereo.copyFrom (1, 0, hostInScratch_, srcCh, 0, N);
            }
        }
        else if (inCh >= 2)
        {
            // Standard: first two channels to L/R.
            outStereo.copyFrom (0, 0, hostInScratch_, 0, 0, N);
            outStereo.copyFrom (1, 0, hostInScratch_, 1, 0, N);
        }
        else if (inCh == 1)
        {
            // Single input channel: duplicate to L/R.
            outStereo.copyFrom (0, 0, hostInScratch_, 0, 0, N);
            outStereo.copyFrom (1, 0, hostInScratch_, 0, 0, N);
        }

        // Optional HpTF in bypass path.
        if (! hptfBypassParamValue_.load(std::memory_order_relaxed))
        {
            juce::dsp::AudioBlock<float> block (outStereo);
            juce::dsp::ProcessContextReplacing<float> ctx (block);
            hptfConv_.process (ctx);
            outStereo.applyGain (0, 0, N, dBtoLin (kHpTfMakeup_dB));
            outStereo.applyGain (1, 0, N, dBtoLin (kHpTfMakeup_dB));
        }

        // Cache this stereo output (used during hot-swaps).
        lastBrtStereo_.setSize (2, outStereo.getNumSamples(), false, false, true);
        lastBrtStereo_.copyFrom (0, 0, outStereo, 0, 0, outStereo.getNumSamples());
        lastBrtStereo_.copyFrom (1, 0, outStereo, 1, 0, outStereo.getNumSamples());
        lastBrtValid_ = true;
        
        // Master gain (smoothed) at the end.
        {
            auto* l = outStereo.getWritePointer (0);
            auto* r = outStereo.getWritePointer (1);
            const int N = outStereo.getNumSamples();
            if (! masterGainLin_.isSmoothing())
            {
                const float g = masterGainLin_.getCurrentValue();
                juce::FloatVectorOperations::multiply (l, g, N);
                juce::FloatVectorOperations::multiply (r, g, N);
            }
            else
            {
                for (int n = 0; n < N; ++n)
                {
                    const float g = masterGainLin_.getNextValue();
                    l[n] *= g; r[n] *= g;
                }
            }
        }
        
        writeStereoToAllTrackChans (buffer, outStereo);
        const int prevBlocks = gT_blocks.fetch_add (1, std::memory_order_relaxed);
        if (((prevBlocks + 1) % 200) == 0) triggerAsyncUpdate();
        return;
    }

    // 6) If any BRT feature toggle changed, apply them quickly (setter calls are cheap).
    if (gBrtFlagsDirty.exchange(false, std::memory_order_acq_rel))
    {
        const bool sp = brtSpatialParamValue_.load (std::memory_order_relaxed);
        const bool ip = brtInterpolationParamValue_.load  (std::memory_order_relaxed);
        const bool it = brtITDParamValue_.load     (std::memory_order_relaxed);
        const bool px = brtParallaxParamValue_.load (std::memory_order_relaxed);
        const bool nf = brtNearfieldParamValue_.load(std::memory_order_relaxed);

        brt_.setSpatializationEnabled (sp);
        brt_.setInterpolationEnabled  (ip);
        brt_.setITDEnabled            (it);
        brt_.setParallaxEnabled       (px);
        brt_.setNearfieldEnabled      (nf);
    }

    // 7) Normal BRT path: pack layout-ordered inputs → BRT → optional HpTF → makeups → master gain.
    auto& outStereo = brtOutStereo_;
    if (outStereo.getNumSamples() != buffer.getNumSamples())
        outStereo.setSize (2, buffer.getNumSamples(), false, false, true);
    outStereo.clear();

    const int S_brt = numLay;
    if (S_brt <= 0)
    {
        // Nothing to render: just output (silence through master gain path).
        {
            auto* l = outStereo.getWritePointer (0);
            auto* r = outStereo.getWritePointer (1);
            const int N = outStereo.getNumSamples();
            if (! masterGainLin_.isSmoothing())
            {
                const float g = masterGainLin_.getCurrentValue();
                juce::FloatVectorOperations::multiply (l, g, N);
                juce::FloatVectorOperations::multiply (r, g, N);
            }
            else
            {
                for (int n = 0; n < N; ++n)
                {
                    const float g = masterGainLin_.getNextValue();
                    l[n] *= g; r[n] *= g;
                }
            }
        }
        
        writeStereoToAllTrackChans (buffer, outStereo);
        const int prevBlocks = gT_blocks.fetch_add (1, std::memory_order_relaxed);
        if (((prevBlocks + 1) % 200) == 0) triggerAsyncUpdate();
        return;
    }

    auto& brtIn = brtInBuf_;
    if (brtIn.getNumChannels() != S_brt || brtIn.getNumSamples() != buffer.getNumSamples())
        brtIn.setSize (juce::jmax (1, S_brt), buffer.getNumSamples(), false, false, true);

    // Map host channels to compact BRT input according to layout host_channel.
    const int inCh = buffer.getNumChannels();
    for (int i = 0; i < S_brt; ++i)
    {
        const int srcCh = currentLayout_[(size_t)i].host_channel;
        if (srcCh >= 0 && srcCh < inCh)
            brtIn.copyFrom (i, 0, hostInScratch_, srcCh, 0, hostInScratch_.getNumSamples());
        else
            brtIn.clear (i, 0, buffer.getNumSamples());
    }
    
    // Try-lock the BRT to avoid blocking during rebuild; fall back to cached audio if busy.
    bool brtDidProcess = false;
    BlockTimer tBrt;
    {
        juce::ScopedTryLock tryLock (brtLock_);
        if (tryLock.isLocked())
        {
            brt_.process (brtIn, outStereo);
            gT_brt_blocks.fetch_add (1, std::memory_order_relaxed);
            brtDidProcess = true;

            // Dynamic power-normalization ~1/sqrt(N) to keep loudness stable as sources change.
            {
                const int Nsrc = juce::jmax (1, numLay);
                if (Nsrc > 1)
                {
                    const float g = 1.0f / std::sqrt ((float) Nsrc);
                    outStereo.applyGain (0, 0, outStereo.getNumSamples(), g);
                    outStereo.applyGain (1, 0, outStereo.getNumSamples(), g);
                }
            }
        }
        else
        {
            // Use the last valid stereo block while BRT is rebuilding.
            if (lastBrtValid_)
            {
                if (lastBrtStereo_.getNumSamples() != buffer.getNumSamples())
                    lastBrtStereo_.setSize (2, buffer.getNumSamples(), true, false, true);

                juce::AudioBuffer<float> tmp (2, lastBrtStereo_.getNumSamples());
                tmp.copyFrom (0, 0, lastBrtStereo_, 0, 0, tmp.getNumSamples());
                tmp.copyFrom (1, 0, lastBrtStereo_, 1, 0, tmp.getNumSamples());

                // Master gain on the copy to keep the cache unscaled.
                {
                    auto* l = tmp.getWritePointer (0);
                    auto* r = tmp.getWritePointer (1);
                    const int N = tmp.getNumSamples();
                    if (! masterGainLin_.isSmoothing())
                    {
                        const float g = masterGainLin_.getCurrentValue();
                        juce::FloatVectorOperations::multiply (l, g, N);
                        juce::FloatVectorOperations::multiply (r, g, N);
                    }
                    else
                    {
                        for (int n = 0; n < N; ++n)
                        {
                            const float g = masterGainLin_.getNextValue();
                            l[n] *= g; r[n] *= g;
                        }
                    }
                }

                writeStereoToAllTrackChans (buffer, tmp);
            }
            const int prevBlocks = gT_blocks.fetch_add (1, std::memory_order_relaxed);
            if (((prevBlocks + 1) % 200) == 0) triggerAsyncUpdate();
            return;
        }
    }

    if (brtDidProcess)
        gT_brt_ticks.fetch_add (juce::Time::getHighResolutionTicks() - tBrt.start, std::memory_order_relaxed);
    
    // Stage-2 makeup gain (post-BRT).
    outStereo.applyGain (0, 0, outStereo.getNumSamples(), dBtoLin (kBrtMakeup_dB));
    outStereo.applyGain (1, 0, outStereo.getNumSamples(), dBtoLin (kBrtMakeup_dB));

    // 8) Optional HpTF filtering (stereo).
    if (! hptfBypassParamValue_.load (std::memory_order_relaxed))
    {
        BlockTimer tHp;
        juce::dsp::AudioBlock<float> block (outStereo);
        juce::dsp::ProcessContextReplacing<float> ctx (block);
        hptfConv_.process (ctx);
        gT_hptf_ticks.fetch_add (juce::Time::getHighResolutionTicks() - tHp.start, std::memory_order_relaxed);
    }
    // Stage-3 makeup gain (only when HpTF ran).
    if (! hptfBypassParamValue_.load (std::memory_order_relaxed))
    {
        outStereo.applyGain (0, 0, outStereo.getNumSamples(), dBtoLin (kHpTfMakeup_dB));
        outStereo.applyGain (1, 0, outStereo.getNumSamples(), dBtoLin (kHpTfMakeup_dB));
    }
    
    // Cache the most recent stereo block for rebuild/hot-swap gaps.
    lastBrtStereo_.setSize (2, outStereo.getNumSamples(), false, false, true);
    lastBrtStereo_.copyFrom (0, 0, outStereo, 0, 0, outStereo.getNumSamples());
    lastBrtStereo_.copyFrom (1, 0, outStereo, 1, 0, outStereo.getNumSamples());
    lastBrtValid_ = true;
    
    // 9) Master output gain (smoothed).
    {
        auto* l = outStereo.getWritePointer (0);
        auto* r = outStereo.getWritePointer (1);
        const int N = outStereo.getNumSamples();
        if (! masterGainLin_.isSmoothing())
        {
            const float g = masterGainLin_.getCurrentValue();
            juce::FloatVectorOperations::multiply (l, g, N);
            juce::FloatVectorOperations::multiply (r, g, N);
        }
        else
        {
            for (int n = 0; n < N; ++n)
            {
                const float g = masterGainLin_.getNextValue();
                l[n] *= g; r[n] *= g;
            }
        }
    }

    // 10) Write the stereo result into host’s buffer and mute any extra outputs.
    writeStereoToAllTrackChans (buffer, outStereo);

    // Periodically trigger async profiling/latency updates on the message thread.
    const int prevBlocks = gT_blocks.fetch_add (1, std::memory_order_relaxed);
    if (((prevBlocks + 1) % 200) == 0) triggerAsyncUpdate();
}

//==============================================================================
// Editor availability flag (we do provide a custom editor).
bool HAWBinauralLabV2AudioProcessor::hasEditor() const
{
    return true;
}

// Creates the plugin’s editor component.
juce::AudioProcessorEditor* HAWBinauralLabV2AudioProcessor::createEditor()
{
    return new HAWBinauralLabV2AudioProcessorEditor (*this);
}

//==============================================================================
// Serialises the parameter state to the host (e.g., for project saves).
void HAWBinauralLabV2AudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = parameters_.copyState();
    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, destData);
}

// Restores the parameter state from the host.
// Also updates cached atomics and schedules a rebuild if needed.
void HAWBinauralLabV2AudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary (data, sizeInBytes))
    {
        if (xml->hasTagName (parameters_.state.getType()))
        {
            parameters_.replaceState (juce::ValueTree::fromXml (*xml));
            
            if (yawParam_ != nullptr)
                yawParamValue_.store (yawParam_->get(), std::memory_order_relaxed);
            if (pitchParam_ != nullptr)
                pitchParamValue_.store (pitchParam_->get(), std::memory_order_relaxed);
            if (rollParam_  != nullptr)
                rollParamValue_.store  (rollParam_->get(),  std::memory_order_relaxed);
            if (masterGainDbParam_ != nullptr)
            {
                const float mg = masterGainDbParam_->get();
                masterGainDbValue_.store (mg, std::memory_order_relaxed);
                masterGainLin_.setCurrentAndTargetValue (masterDbToLin (mg));
            }

            // Apply restored choices (HRTF/Layout/etc.) on the message thread.
            reconfigPending_.store (true, std::memory_order_relaxed);
            triggerAsyncUpdate();
        }
    }
}

//==============================================================================
// Factory function required by JUCE: creates a new instance of the processor.
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new HAWBinauralLabV2AudioProcessor();
}
