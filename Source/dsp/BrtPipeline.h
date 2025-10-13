// BrtPipeline.h
// Lightweight wrapper around the BRT library.
// Owns listener/model objects, sources and preallocated buffers,
// provides a RT-safe process(SxN -> 2xN) entry point, and exposes
// a small non-RT control surface for (re)building the model.

#pragma once
#include <JuceHeader.h>
#include <atomic>
#include <string>
#include <vector>
#include "BRTLibrary.h"

// Immutable configuration used when (re)preparing the BRT pipeline.
struct BrtConfig {
    std::string hrtfPath;  // absolute or bundle-relative HRTF path
    std::string sosPath;   // optional Nearfield/SOS path

    // Feature flags (default = current behaviour)
    bool enableNearfield      = false;
    bool enableSpatialization = true;
    bool enableITD            = true;
    bool enableParallax       = true;
    bool enableInterpolation  = true;

    // Speaker poses for the current room layout (world space)
    std::vector<Common::CTransform> speakerLayout;
};

class BrtPipeline {
public:
    // Non-RT ONLY: create listener/model and (re)load HRTF; sets SR/BS and flags.
    void prepare (double sampleRate, int blockSize, const BrtConfig& cfg);

    // Non-RT ONLY: change number of sources (create/connect models, allocate).
    void setNumSources (int numSources);

    // Non-RT PREFERRED: update speaker poses and listener pose outside RT.
    void setSpeakerLayout (const std::vector<Common::CTransform>& poses);
    void setListenerTransform (const Common::CTransform& T);
    void setSourcePose (int idx, const Common::CTransform& T);

    // Non-RT ONLY: inform about block-size change if a reinit is needed.
    void handleBlockSizeChange (int newBlockSize);

    // Non-RT ONLY: load/swap HRTF at runtime.
    void setHrtfPath (const std::string& path);

    // Non-RT ONLY: toggle Nearfield model and (optionally) load SOS filters.
    void enableNearfield (bool on, const std::string& sosPath);
    void setNearfieldEnabled (bool on);

    // Runtime feature toggles for the listener model (cheap, no realloc).
    void setSpatializationEnabled (bool on);
    void setITDEnabled            (bool on);
    void setParallaxEnabled       (bool on);
    void setInterpolationEnabled  (bool on);

    // Simple input/output trims (linear gains applied inside process()).
    void setInputTrimDb  (float db);  // e.g. -12 dB
    void setOutputTrimDb (float db);  // e.g.  -3 dB

    // Total pipeline latency in samples (FFT/partitioning + delays + BRT).
    [[nodiscard]] int getLatencySamples() const noexcept { return totalLatencySamplesCached_; }

    // Report stage latencies so the sum stays cached and RT-cheap.
    void setConvolutionLatencySamples (int samples) noexcept { convLatencySamples_ = juce::jmax (0, samples); updateTotalLatency_(); }
    void setBrtInternalLatencySamples (int samples) noexcept { brtLatencySamples_  = juce::jmax (0, samples); updateTotalLatency_(); }

    // Optional: reserve capacity for sources to avoid reallocations later.
    void reserveSources (int maxSources) noexcept;

    // RT-safe render: expects SxN mono input (one channel per source), writes 2xN stereo.
    // No heap allocations, no locks, no Begin/EndSetup here.
    void process (const juce::AudioBuffer<float>& in, juce::AudioBuffer<float>& outStereo);

private:
    // --- BRT core ownership ---------------------------------------------------

    Common::CGlobalParameters global_;   // sample rate / block size for BRT
    BRTBase::CBRTManager brtManager_;
    std::shared_ptr<BRTBase::CListener> listener_;
    std::shared_ptr<BRTListenerModel::CListenerDirectHRTFConvolutionModel> listenerModel_;
    std::shared_ptr<BRTServices::CHRTF>       hrtf_;
    std::shared_ptr<BRTServices::CSOSFilters> sos_;   // optional Nearfield/SOS

    // Per-source state owned by this wrapper.
    struct SourceEntry {
        std::string id;   // unique ID for BRT manager (generation-based)
        std::shared_ptr<BRTSourceModel::CSourceOmnidirectionalModel> model;
        Common::CTransform  pose;     // world transform for the source
        CMonoBuffer<float>  monoBrt;  // preallocated per-source mono buffer (N)
    };
    std::vector<SourceEntry> sources_;

    // Double-buffered stereo output to avoid read/write overlap (lock-free publish).
    struct StereoBank { CMonoBuffer<float> L; CMonoBuffer<float> R; };
    StereoBank stereoBanks_[2];
    std::atomic<int> activeBank_ { 0 };   // index of the currently published bank

    // Listener pose used for the current render.
    Common::CTransform listenerTransform_;

    // Bumps every time setNumSources() changes the set; helps create unique IDs.
    std::size_t sourceGeneration_ { 0 };

    int    blockSize_  = 0;
    double sampleRate_ = 0.0;

    // Non-RT helpers to build and configure listener/model.
    void createListenerAndModel_();                // wraps BeginSetup/EndSetup
    bool loadHrtf_   (const std::string& path);
    void loadNearfield_ (const std::string& path);

    // Currently active HRTF path (for logging/queries).
    std::string activeHrtfPath_;

    // Simple trims cached as linear gains.
    float inputTrimGain_  { 1.0f };
    float outputTrimGain_ { 1.0f };

    // Current model feature flags mirrored locally (cheap to re-apply).
    bool spatializationOn_ { true };
    bool itdOn_            { true };
    bool parallaxOn_       { true };
    bool interpolationOn_  { true };
    bool nearfieldOn_      { false };

    // Push all current flags into the listener model (no heap/locks).
    void applyModelFlags_();

    // --- Preallocation / capacity management ---------------------------------

    int maxSourcesReserved_ { 0 };  // lower bound to avoid frequent growth
    void allocateForBlock_ (int numSources, int blockSize); // allocate SxN + L/R
    void ensureStereoBankSize_ (int blockSize) noexcept;    // grow L/R banks if needed

    // RT render into a specific stereo bank (no allocations/locks).
    void renderToBank_ (const juce::AudioBuffer<float>& in, int bankIndex) noexcept;

    // --- Latency accounting (in samples) -------------------------------------

    int convLatencySamples_   { 0 };  // e.g. partition size - 1
    int delayMaxSamples_      { 0 };  // max geometric delay derived from layout
    int brtLatencySamples_    { 0 };  // internal BRT buffering if any
    int totalLatencySamplesCached_ { 0 }; // cheap to query on audio thread

    // Compute max relative delay across sources (based on current layout).
    int computeMaxDelaySamplesFromLayout_() noexcept;

    // Keep the total latency sum up to date; no branching in RT code.
    void updateTotalLatency_() noexcept
    {
        const int a = (convLatencySamples_ > 0) ? convLatencySamples_ : 0;
        const int b = (delayMaxSamples_    > 0) ? delayMaxSamples_    : 0;
        const int c = (brtLatencySamples_  > 0) ? brtLatencySamples_  : 0;
        totalLatencySamplesCached_ = a + b + c;
    }

    // Sanity check used in process(): input must provide at least S channels.
    inline bool sizesMatch_ (const juce::AudioBuffer<float>& in) const noexcept
    {
        // Block size is coordinated elsewhere; we only verify channel count.
        return in.getNumChannels() >= (int) sources_.size();
    }
};
