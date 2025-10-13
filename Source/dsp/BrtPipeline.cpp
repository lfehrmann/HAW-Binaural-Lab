// BrtPipeline.cpp
// Runtime wrapper around the BRT library:
// - Owns listener/model objects and per-source buffers
// - Preallocates all audio memory (RT-safe)
// - Exposes a simple non-RT control surface (prepare, flags, HRTF, layout)
// - Provides RT process(): S mono inputs -> 2-channel binaural stereo

#include "BrtPipeline.h"
#include "BrtConfiguration.hpp"
#include "BRTLibrary.h"
#include "AppUtils.hpp"
#include <cstring>
#include <algorithm>
#include <cmath>

// #define BRTPIP_SWAP_EARS 1  // Optional: enable only for diagnostics

namespace {
    // Fixed IDs used to create/connect listener + model
    static constexpr const char* kListenerId      = "Listener_0";
    static constexpr const char* kListenerModelId = "ListenerModel_DirectHRTF";
}

namespace {
    inline int roundToInt (double x) { return (int) std::lround (x); }
}

// ========================= Capacity / Preallocation ==========================

void BrtPipeline::reserveSources (int maxSources) noexcept
{
    // Ensure vector capacity so later resizes won't reallocate in RT code
    const int want = juce::jmax (0, maxSources);
    if (want <= maxSourcesReserved_)
        return;

    sources_.reserve (want);
    maxSourcesReserved_ = want;
}

void BrtPipeline::prepare (double sampleRate, int blockSize, const BrtConfig& cfg)
{
    // One-time setup done off the audio thread:
    // set global SR/BS, create listener+model, load HRTF/SOS, apply flags,
    // cache layout, preallocate buffers, compute latency.
    sampleRate_ = sampleRate;
    blockSize_  = blockSize;

    // Global BRT config (must match host audio settings)
    global_.SetSampleRate (sampleRate_);
    global_.SetBufferSize (blockSize_);

    // Create listener + model once
    createListenerAndModel_();
    activeHrtfPath_.clear();
    if (! cfg.hrtfPath.empty())
        loadHrtf_ (cfg.hrtfPath);

    // Optional nearfield (SOS) setup
    nearfieldOn_ = cfg.enableNearfield;
    if (nearfieldOn_ && ! cfg.sosPath.empty())
        loadNearfield_ (cfg.sosPath);

    // Mirror feature flags locally and push to the model
    spatializationOn_ = cfg.enableSpatialization;
    itdOn_            = cfg.enableITD;
    parallaxOn_       = cfg.enableParallax;
    interpolationOn_  = cfg.enableInterpolation;
    applyModelFlags_();

    // Cache speaker layout and push initial poses (non-RT)
    if (! cfg.speakerLayout.empty())
        setSpeakerLayout (cfg.speakerLayout);

    // Default trims
    inputTrimGain_  = 1.0f;
    outputTrimGain_ = 1.0f;

    // Preallocate for expected number of sources and current block size
    reserveSources ((int) cfg.speakerLayout.size());
    allocateForBlock_ ((int) cfg.speakerLayout.size(), blockSize_);
    // Make sure BRT source models exist before first process()
    setNumSources ((int) cfg.speakerLayout.size());
    
    // Initial latency cache (relative geometric delay + internal stages)
    delayMaxSamples_   = computeMaxDelaySamplesFromLayout_();
    brtLatencySamples_ = 0; // BRT model contributes no extra block latency here

    updateTotalLatency_();
}

void BrtPipeline::setNumSources (int numSources)
{
    // Grow/shrink our source list and ensure BRT source models are connected.
    const int S = juce::jmax (0, numSources);
    reserveSources (S);

    if ((int) sources_.size() != S)
        sources_.resize (S);

    // Create and connect any missing source models, and apply current poses
    if (auto base = brtManager_.GetListenerModel<BRTListenerModel::CListenerModelBase> (kListenerModelId))
    {
        brtManager_.BeginSetup();
        for (int i = 0; i < S; ++i)
        {
            if (! sources_[i].model)
            {
                if (sources_[i].id.empty())
                    sources_[i].id = std::string("Src_") + std::to_string(sourceGeneration_) + "_" + std::to_string(i);
                
                sources_[i].model = brtManager_.CreateSoundSource<BRTSourceModel::CSourceOmnidirectionalModel> (sources_[i].id);
                if (sources_[i].model)
                    base->ConnectSoundSource (sources_[i].model);
            }
        
            if (sources_[i].model)
                sources_[i].model->SetSourceTransform (sources_[i].pose);
        }
        brtManager_.EndSetup();
    }

    // Adjust per-source mono buffers and stereo banks
    allocateForBlock_ (S, blockSize_);

    // Recompute relative delay (latency) with the new layout size
    delayMaxSamples_ = computeMaxDelaySamplesFromLayout_();
    updateTotalLatency_();
}

void BrtPipeline::setSpeakerLayout (const std::vector<Common::CTransform>& poses)
{
    // Cache poses, pre-size buffers, and push transforms (non-RT safe).
    reserveSources ((int) poses.size());

    const int S = (int) poses.size();
    if ((int) sources_.size() < S)
        sources_.resize (S);

    for (int i = 0; i < S; ++i)
        sources_[i].pose = poses[(size_t) i];

    // Push transforms to already existing source models (if any)
    if (S > 0)
    {
        brtManager_.BeginSetup();
        for (int i = 0; i < S; ++i)
        {
            if (sources_[i].model)
                sources_[i].model->SetSourceTransform (sources_[i].pose);
        }
        brtManager_.EndSetup();
    }

    // Update latency contribution from geometric delay
    delayMaxSamples_ = computeMaxDelaySamplesFromLayout_();
    updateTotalLatency_();

    // Ensure per-source buffers fit the current block size
    allocateForBlock_ (S, blockSize_);
}

void BrtPipeline::setSourcePose (int idx, const Common::CTransform& T)
{
    // Update a single source pose and push it to the model.
    if (idx < 0 || static_cast<size_t>(idx) >= sources_.size())
        return;

    auto& s = sources_[ (size_t) idx ];
    s.pose = T;

    if (s.model)
    {
        brtManager_.BeginSetup();
        s.model->SetSourceTransform (T);
        brtManager_.EndSetup();
        delayMaxSamples_ = computeMaxDelaySamplesFromLayout_();
        updateTotalLatency_();
    }
}

void BrtPipeline::setListenerTransform (const Common::CTransform& T)
{
    // Store and commit listener transform (non-RT).
    listenerTransform_ = T;

    if (listener_)
    {
        brtManager_.BeginSetup();
        listener_->SetListenerTransform (listenerTransform_);
        brtManager_.EndSetup();
    }
}

void BrtPipeline::handleBlockSizeChange (int newBlockSize)
{
    // Re-prepare buffer capacities if host block size changes.
    if (newBlockSize <= 0 || newBlockSize == blockSize_)
        return;

    blockSize_ = newBlockSize;
    global_.SetBufferSize (blockSize_);

    allocateForBlock_ ((int) sources_.size(), blockSize_);

    // If convolution partitioning depends on block size, update here.
    // convLatencySamples_ = convolutionStage.getLatencySamples();

    updateTotalLatency_();
}

void BrtPipeline::setHrtfPath (const std::string& path)
{
    // Swap current HRTF (non-RT)
    loadHrtf_ (path);
}

void BrtPipeline::enableNearfield (bool on, const std::string& sosPath)
{
    // Toggle nearfield processing and (optionally) load SOS filters.
    nearfieldOn_ = on;

    if (on && ! sosPath.empty())
    {
        loadNearfield_ (sosPath);
    }
    else
    {
        // Remove nearfield effect + filters on the model
        if (listenerModel_)
        {
            brtManager_.BeginSetup();
            listenerModel_->DisableNearFieldEffect();
            listenerModel_->RemoveNearFierldCompensationFilters();
            brtManager_.EndSetup();
        }
        sos_.reset();
    }

    applyModelFlags_();
}

void BrtPipeline::setNearfieldEnabled (bool on)
{
    // Toggle nearfield with auto-loading SOS filters at the current SR.
    nearfieldOn_ = on;

    if (nearfieldOn_ && !sos_)
    {
        auto sosFile = BRTConfiguration::sosPathFor (sampleRate_);
        if (sosFile.existsAsFile())
        {
            loadNearfield_ (sosFile.getFullPathName().toStdString());
            DBG ("[BRT] Auto-loaded Nearfield SOS: " << sosFile.getFullPathName());
        }
        else
        {
            DBG ("[BRT] Nearfield ON, but no SOS file found for SR=" << sampleRate_
                 << " (looked under resources/app-support 'sos/' folder).");
        }
    }
    else if (!nearfieldOn_ && listenerModel_)
    {
        brtManager_.BeginSetup();
        listenerModel_->DisableNearFieldEffect();
        listenerModel_->RemoveNearFierldCompensationFilters();
        brtManager_.EndSetup();
        sos_.reset();
        DBG ("[BRT] Nearfield OFF: detached SOS filters.");
    }

    applyModelFlags_();
}

void BrtPipeline::setSpatializationEnabled (bool on)
{
    spatializationOn_ = on;
    applyModelFlags_();
}

void BrtPipeline::setITDEnabled (bool on)
{
    itdOn_ = on;
    applyModelFlags_();
}

void BrtPipeline::setParallaxEnabled (bool on)
{
    parallaxOn_ = on;
    applyModelFlags_();
}

void BrtPipeline::setInterpolationEnabled (bool on)
{
    interpolationOn_ = on;
    applyModelFlags_();
}

void BrtPipeline::process (const juce::AudioBuffer<float>& in, juce::AudioBuffer<float>& outStereo)
{
    // Real-time entry point: copy S mono inputs, BRT render, publish L/R to out.
    jassert (sizesMatch_(in));

    const int S = (int) sources_.size();
    const int N = in.getNumSamples();

    if (outStereo.getNumChannels() < 2 || ! listener_ || ! listenerModel_ || S == 0)
    {
        outStereo.clear();
        return;
    }

    // Host block size can vary; ensure capacities are correct without allocating
    if (N != blockSize_)
        allocateForBlock_ (S, N);
    else
        ensureStereoBankSize_ (N);
    
    // Copy input channels to per-source mono buffers and bind to BRT sources
    for (int s = 0; s < S; ++s)
    {
        const int inNC = in.getNumChannels();
        float* dst     = sources_[s].monoBrt.data();

        if (inNC <= 0)
        {
            std::memset (dst, 0, sizeof(float) * (size_t) N);
            if (sources_[s].model)
                sources_[s].model->SetBuffer (sources_[s].monoBrt);
            continue;
        }

        int inCh = 0;
        if (inNC >= S)
            inCh = s;                               // 1:1 mapping when host provides ≥ S chans
        else
            inCh = juce::jlimit (0, inNC - 1, s);   // clamp to last available input

        const float* src = in.getReadPointer (inCh);

        if (inputTrimGain_ == 1.0f)
            std::memcpy (dst, src, sizeof(float) * (size_t) N);
        else
        {
            const float g = inputTrimGain_;
            for (int n = 0; n < N; ++n)
                dst[n] = src[n] * g;
        }

        if (sources_[s].model)
            sources_[s].model->SetBuffer (sources_[s].monoBrt);
    }

    // Select inactive stereo bank (double buffering avoids overlap)
    const int readBank  = activeBank_.load (std::memory_order_acquire);
    const int writeBank = 1 - readBank;

    // Render into the write bank (no allocations/locks)
    renderToBank_ (in, writeBank);

    // Publish the new bank atomically
    activeBank_.store (writeBank, std::memory_order_release);

    // Copy published bank into the plugin's stereo output (with optional trim)
    const auto& bank = stereoBanks_[writeBank];
    jassert ((int) bank.L.size() >= N && (int) bank.R.size() >= N);

    float* L = outStereo.getWritePointer (0);
    float* R = outStereo.getWritePointer (1);
    const float* srcL = bank.L.data();
    const float* srcR = bank.R.data();

    if (outputTrimGain_ == 1.0f)
    {
        std::memcpy (L, srcL, sizeof(float) * (size_t) N);
        std::memcpy (R, srcR, sizeof(float) * (size_t) N);
    }
    else
    {
        const float g = outputTrimGain_;
        for (int n = 0; n < N; ++n)
        {
            L[n] = srcL[n] * g;
            R[n] = srcR[n] * g;
        }
    }

    // Clear any extra output channels beyond L/R (safety)
    for (int ch = 2; ch < outStereo.getNumChannels(); ++ch)
        outStereo.clear (ch, 0, N);
}

// ============================== Private Helpers ==============================

int BrtPipeline::computeMaxDelaySamplesFromLayout_() noexcept
{
    // Estimate max relative geometric delay (max distance at c≈343 m/s).
    if (sources_.empty() || sampleRate_ <= 0.0)
        return 0;

    double maxDist = 0.0;
    for (const auto& s : sources_)
    {
        const auto pos = s.pose.GetPosition();
        const double d = std::sqrt (pos.x * pos.x + pos.y * pos.y + pos.z * pos.z);
        if (d > maxDist) maxDist = d;
    }

    const double samples = (maxDist / 343.0) * sampleRate_;
    return (int) std::ceil (samples);
}

void BrtPipeline::allocateForBlock_ (int numSources, int blockSize)
{
    // Ensure all per-source and stereo-bank buffers are sized to S x N.
    const int S = juce::jmax (0, numSources);
    const int N = juce::jmax (1, blockSize);

    if ((int) sources_.size() < S)
        sources_.resize (S);

    for (int i = 0; i < S; ++i)
        sources_[i].monoBrt.resize (N);

    ensureStereoBankSize_ (N);

    // Keep latency cache valid; nothing heavy here
    updateTotalLatency_();
}

void BrtPipeline::createListenerAndModel_()
{
    // Create listener + direct-HRTF model once, and connect them.
    if (listener_ && listenerModel_)
        return;
    
    // Listener
    brtManager_.BeginSetup();
    listener_ = brtManager_.CreateListener<BRTBase::CListener> (kListenerId);
    brtManager_.EndSetup();
    jassert (listener_ != nullptr);
    
    // Use stored listener transform or origin by default
    if (listenerTransform_.GetPosition() == Common::CVector3())
    {
        Common::CTransform initPose;
        initPose.SetPosition (Common::CVector3 (0.f, 0.f, 0.f));
        listenerTransform_ = initPose;
    }

    brtManager_.BeginSetup();
    listener_->SetListenerTransform (listenerTransform_);
    brtManager_.EndSetup();
    
    // Listener model (Direct HRTF convolution)
    brtManager_.BeginSetup();
    listenerModel_ = brtManager_.CreateListenerModel<BRTListenerModel::CListenerDirectHRTFConvolutionModel> (kListenerModelId);
    brtManager_.EndSetup();
    jassert (listenerModel_ != nullptr);
    
    // Connect listener ↔ model (idempotent in practice)
    brtManager_.BeginSetup();
    bool ok = listener_->ConnectListenerModel (kListenerModelId);
    brtManager_.EndSetup();
    
    if (! ok)
    {
        // Non-fatal: model may already be connected
        DBG ("[BRT] ConnectListenerModel failed (possibly already connected). ListenerID=" << kListenerId
             << ", ModelID=" << kListenerModelId);
    }
    
    // Enable model by default (feature flags applied later)
    listenerModel_->EnableModel();

    DBG (juce::String::formatted(
         "[BRT] ListenerModel status: ModelEnabled=%d, SpatializationEnabled=%d, "
         "InterpolationEnabled=%d, ITDEnabled=%d, ParallaxEnabled=%d, NearFieldEffectEnabled=%d",
         (int) listenerModel_->IsModelEnabled(),
         (int) listenerModel_->IsSpatializationEnabled(),
         (int) listenerModel_->IsInterpolationEnabled(),
         (int) listenerModel_->IsITDSimulationEnabled(),
         (int) listenerModel_->IsParallaxCorrectionEnabled(),
         (int) listenerModel_->IsNearFieldEffectEnabled()));
}

bool BrtPipeline::loadHrtf_ (const std::string& path)
{
    // Load HRTF sofa and attach to the model (if SR matches).
    if (path.empty()) return false;

    auto newHrtf = std::make_shared<BRTServices::CHRTF>();
    const bool loaded = AppUtils::LoadHRTFSofaFile (path, newHrtf);

    if (!loaded)
    {
        DBG ("[BRT] HRTF load rejected, keeping previous (likely SR mismatch). File: "
             << path << "  expectedSR=" << sampleRate_);
        return false;
    }

    hrtf_ = std::move (newHrtf);
    activeHrtfPath_ = path;

    if (listenerModel_)
    {
        brtManager_.BeginSetup();
        listenerModel_->SetHRTF (hrtf_);
        brtManager_.EndSetup();
        DBG ("[BRT] HRTF successfully set on listenerModel from " << activeHrtfPath_);
    }
    updateTotalLatency_();
    return true;
}

void BrtPipeline::loadNearfield_ (const std::string& sosPath)
{
    // Load nearfield SOS filters and attach to the model (non-RT).
    sos_ = std::make_shared<BRTServices::CSOSFilters>();
    const bool ok = AppUtils::LoadNearFieldSOSFilter (sosPath, sos_);
    if (! ok)
    {
        // Remove any previously attached nearfield filters
        if (listenerModel_)
        {
            brtManager_.BeginSetup();
            listenerModel_->DisableNearFieldEffect();
            listenerModel_->RemoveNearFierldCompensationFilters();
            brtManager_.EndSetup();
        }
        sos_.reset();
        return;
    }
    
    if (listenerModel_)
    {
        brtManager_.BeginSetup();
        listenerModel_->SetNearFieldCompensationFilters (sos_);
        brtManager_.EndSetup();
        
        DBG ("[BRT] Nearfield SOS filters successfully set on listenerModel from " << sosPath);
    }
    updateTotalLatency_();
}

void BrtPipeline::applyModelFlags_()
{
    // Push current feature toggles into the listener model (cheap, non-RT).
    if (! listenerModel_)
        return;
    
    brtManager_.BeginSetup();
    
    if (spatializationOn_) listenerModel_->EnableSpatialization();
    else                   listenerModel_->DisableSpatialization();
    
    if (itdOn_) listenerModel_->EnableITDSimulation();
    else        listenerModel_->DisableITDSimulation();
    
    if (parallaxOn_) listenerModel_->EnableParallaxCorrection();
    else             listenerModel_->DisableParallaxCorrection();
    
    if (interpolationOn_) listenerModel_->EnableInterpolation();
    else                  listenerModel_->DisableInterpolation();
    
    // Nearfield only if flag is ON and filters exist
    if (nearfieldOn_ && sos_) listenerModel_->EnableNearFieldEffect();
    else                      listenerModel_->DisableNearFieldEffect();
    
    brtManager_.EndSetup();

    DBG (juce::String::formatted(
         "[BRT] Model feature flags: spatializationOn=%d, itdOn=%d, parallaxOn=%d, interpolationOn=%d, nearfieldOn=%d (sosAttached=%d)",
         (int)spatializationOn_,
         (int)itdOn_,
         (int)parallaxOn_,
         (int)interpolationOn_,
         (int)nearfieldOn_,
         sos_ ? 1 : 0));
}

void BrtPipeline::setInputTrimDb (float db)
{
    // Cache linear input trim (applied before BRT)
    inputTrimGain_ = std::pow (10.0f, db / 20.0f);
}

void BrtPipeline::setOutputTrimDb (float db)
{
    // Cache linear output trim (applied after BRT)
    outputTrimGain_ = std::pow (10.0f, db / 20.0f);
}

void BrtPipeline::ensureStereoBankSize_ (int blockSize) noexcept
{
    // Keep both L/R banks sized to N; no new allocations for same capacity.
    const int N = juce::jmax (1, blockSize);
    for (int b = 0; b < 2; ++b)
    {
        stereoBanks_[b].L.resize (N);
        stereoBanks_[b].R.resize (N);
    }
}

void BrtPipeline::renderToBank_ (const juce::AudioBuffer<float>& in, int bankIndex) noexcept
{
    // Run BRT graph and fetch L/R into the selected bank (RT-safe).
    jassert (bankIndex == 0 || bankIndex == 1);

    auto& bank = stereoBanks_[bankIndex];
    const int N = in.getNumSamples();

    // Safety: bank must be at least N samples long
    if ((int) bank.L.size() < N || (int) bank.R.size() < N)
        ensureStereoBankSize_ (N);

    // Render whole listener model (no Begin/EndSetup here!)
    brtManager_.ProcessAll();

    // Fetch stereo result
    listener_->GetBuffers (bank.L, bank.R);
}
