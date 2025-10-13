// PluginProcessor.h
// - Defines the processor class, parameters, and RT-safe caches/buffers.
// - Comments explain intent and lifetime without over-explaining JUCE basics.


#pragma once

#include <JuceHeader.h>
#include "dsp/BrtPipeline.h"
#include "dsp/BrtConfiguration.hpp"
#include "dsp/ConvolutionStage.hpp"
#include <limits>

//==============================================================================
/// Main processor: owns the signal path (room convolution -> binaural -> HpTF),
/// exposes parameters (APVTS) and performs RT-safe processing.
class HAWBinauralLabV2AudioProcessor  : public juce::AudioProcessor,
                                        public juce::AudioProcessorValueTreeState::Listener,
                                        private juce::AsyncUpdater
{
public:
    //==============================================================================
    HAWBinauralLabV2AudioProcessor();
    ~HAWBinauralLabV2AudioProcessor() override;
    
    /// Default bus layout at creation time (host may reconfigure later).
    static juce::AudioProcessor::BusesProperties createBuses();

    //==============================================================================
    /// Allocates and prepares DSP for the given sample-rate and block-size.
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    
    /// Frees temporary resources when audio stops.
    void releaseResources() override;

   #ifndef JucePlugin_PreferredChannelConfigurations
    /// Host bus-layout validation (e.g. N-in == N-out policies).
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
   #endif
    
    /// Realtime processing entry point.
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    //==============================================================================
    /// Creates the plugin UI.
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    //==============================================================================
    /// Basic plugin metadata.
    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    //==============================================================================
    /// Program handling (unused by most modern hosts; kept for completeness).
    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram (int index) override;
    const juce::String getProgramName (int index) override;
    void changeProgramName (int index, const juce::String& newName) override;

    //==============================================================================
    /// Persist current state to a byte block.
    void getStateInformation (juce::MemoryBlock& destData) override;

    /// Restore state from a byte block.
    void setStateInformation (const void* data, int sizeInBytes) override;

    /// Expose APVTS to the editor and host automation.
    juce::AudioProcessorValueTreeState& getParameters() { return parameters_; }
  
    /// Parameter listener: RT-safe value mirroring and scheduling reconfigures.
    void parameterChanged (const juce::String& paramID, float newValue) override;
    
    /// Lightweight alias often expected by generic editor code.
    juce::AudioProcessorValueTreeState& apvts() { return parameters_; }
    const juce::AudioProcessorValueTreeState& apvts() const { return parameters_; }
 
    // Param-ID getters for the editor (avoid exposing raw member pointers).
    const juce::String& id_layout()           const { jassert(layoutParam_);           return layoutParam_->paramID; }
    const juce::String& id_roomBypass()       const { jassert(roomBypassParam_);       return roomBypassParam_->paramID; }
    const juce::String& id_addDelay()         const { jassert(addDelayParam_);         return addDelayParam_->paramID; }

    const juce::String& id_hrtf()             const { jassert(hrtfParam_);             return hrtfParam_->paramID; }
    const juce::String& id_brtBypass()        const { jassert(brtBypassParam_);        return brtBypassParam_->paramID; }
    const juce::String& id_brtInterpolation() const { jassert(brtInterpolationParam_); return brtInterpolationParam_->paramID; }
    const juce::String& id_brtITD()           const { jassert(brtITDParam_);           return brtITDParam_->paramID; }
    const juce::String& id_brtParallax()      const { jassert(brtParallaxParam_);      return brtParallaxParam_->paramID; }
    const juce::String& id_brtNearfield()     const { jassert(brtNearfieldParam_);     return brtNearfieldParam_->paramID; }

    const juce::String& id_hptf()             const { jassert(hptfParam_);             return hptfParam_->paramID; }
    const juce::String& id_hptfBypass()       const { jassert(hptfBypassParam_);       return hptfBypassParam_->paramID; }

    const juce::String& id_yaw()              const { jassert(yawParam_);              return yawParam_->paramID; }
    const juce::String& id_pitch()            const { jassert(pitchParam_);            return pitchParam_->paramID; }
    const juce::String& id_roll()             const { jassert(rollParam_);             return rollParam_->paramID; }

    const juce::String& id_masterGainDb()     const { jassert(masterGainDbParam_);     return masterGainDbParam_->paramID; }
private:
    //==============================================================================
    // ------------------------------ DSP core -------------------------------------
    /// Binaural renderer pipeline (anechoic processing).
    BrtPipeline brt_;
    /// Configuration/state for the renderer (HRTFs, options, etc.).
    BrtConfig   brtCfg_;
    
    // --------------------------- Host I/O cache ----------------------------------
    /// Last block-size seen in prepare/process (used to pre-size buffers).
    int         lastBlockSize_ { 0 };
    /// Last sample-rate seen in prepare/process (used for delay/HRTF reload).
    double      lastSampleRate_ { 0.0 };
    
    // ----------------------------- Parameters ------------------------------------
    /// Central parameter store (automation, state, attachments).
    juce::AudioProcessorValueTreeState parameters_ { *this, nullptr };
    
    /// Choice parameter: HRTF selection.
    juce::AudioParameterChoice* hrtfParam_   { nullptr };
    /// Choice parameter: room layout / speaker config.
    juce::AudioParameterChoice* layoutParam_ { nullptr };
    
    /// Listener yaw (degrees).
    juce::AudioParameterFloat*  yawParam_    { nullptr };
    /// Listener pitch (degrees).
    juce::AudioParameterFloat* pitchParam_ = nullptr;
    /// Listener roll (degrees).
    juce::AudioParameterFloat* rollParam_  = nullptr;
    
    /// BRT on/off (internal bypass).
    juce::AudioParameterBool*   brtBypassParam_  { nullptr };
    /// Stage-1 (room) bypass.
    juce::AudioParameterBool*   roomBypassParam_ { nullptr };
    
    /// Choice parameter: Headphone transfer function file.
    juce::AudioParameterChoice* hptfParam_ = nullptr;
    /// Convolver for headphone compensation (Stage 3).
    juce::dsp::Convolution      hptfConv_;
    /// Headphone compensation on/off.
    juce::AudioParameterBool*   hptfBypassParam_ { nullptr };
    
    /// Add relative distance delays (based on layout radii).
    juce::AudioParameterBool* addDelayParam_ = nullptr;
    
    /// Master output gain (dB).
    juce::AudioParameterFloat* masterGainDbParam_ { nullptr }; // Master output gain (dB)

    // ------------------------ BRT feature toggles --------------------------------
    /// Enable anechoic spatialization.
    juce::AudioParameterBool*   brtSpatialParam_      { nullptr }; // Spatialization on/off
    /// Enable HRTF interpolation.
    juce::AudioParameterBool*   brtInterpolationParam_{ nullptr }; // HRTF interpolation on/off
    /// Enable ITD model.
    juce::AudioParameterBool*   brtITDParam_          { nullptr }; // ITD simulation on/off
    /// Enable parallax correction.
    juce::AudioParameterBool*   brtParallaxParam_     { nullptr }; // Parallax correction on/off
    /// Enable near-field effect (SOS).
    juce::AudioParameterBool*   brtNearfieldParam_    { nullptr }; // Near-field correction on/off
    
    // --------------------------- RT-safe mirrors ---------------------------------
    /// RT copies of orientation parameters.
    std::atomic<float> yawParamValue_  { 0.0f };
    std::atomic<float> pitchParamValue_ { 0.0f };
    std::atomic<float> rollParamValue_  { 0.0f };
    
    /// Last applied orientation (NaN means "no value yet").
    std::atomic<float> lastYawApplied_ { std::numeric_limits<float>::quiet_NaN() };
    std::atomic<float> lastPitchApplied_ { std::numeric_limits<float>::quiet_NaN() };
    std::atomic<float> lastRollApplied_  { std::numeric_limits<float>::quiet_NaN() };
    
    /// RT copies of stage bypasses/toggles.
    std::atomic<bool>  brtBypassParamValue_  { false };
    std::atomic<bool>  roomBypassParamValue_ { false };
    std::atomic<bool>  hptfBypassParamValue_ { false };
    std::atomic<bool> addDelayParamValue_ { true };
    
    /// RT copy of master output gain (dB).
    std::atomic<float> masterGainDbValue_ { 0.0f };
    
    /// RT copies of BRT feature flags.
    std::atomic<bool>  brtSpatialParamValue_       { true };
    std::atomic<bool>  brtInterpolationParamValue_ { false };
    std::atomic<bool>  brtITDParamValue_           { true };
    std::atomic<bool>  brtParallaxParamValue_      { true };
    std::atomic<bool>  brtNearfieldParamValue_     { true };
    
    // ----------------------- Current layout snapshot -----------------------------
    /// Parsed speaker configuration of the selected layout.
    std::vector<SpeakerConfig> currentLayout_;
    
    // ------------------------- Async reconfiguration -----------------------------
    /// AsyncUpdater callback (message thread): schedules/executes non-RT work.
    void handleAsyncUpdate() override;

    /// Rebuilds BRT and related resources after parameter changes (message thread).
    void rebuildBrtForCurrentParams();
    
    /// Flags HpTF reload on the audio thread; executed safely on message thread.
    std::atomic<bool> hptfReloadPending_ { false };
    void reloadHpTfConvolver_();
    
    // -------------------- Last stable stereo for glitch-hiding -------------------
    /// Last valid stereo block from BRT (used if a rebuild happens mid-stream).
    juce::AudioBuffer<float> lastBrtStereo_;
    std::atomic<bool> lastBrtValid_ { false };
    
    // --------------------- Preallocated processing buffers -----------------------
    /// BRT input (S x N). Resized for current layout and block size.
    juce::AudioBuffer<float> brtInBuf_;
    /// BRT stereo output (2 x N).
    juce::AudioBuffer<float> brtOutStereo_;
    /// Exact mirror of host inputs (inCh x N) – never trim this.
    juce::AudioBuffer<float> hostInScratch_;
    
    /// Ensures process buffers match current S and N (implemented in .cpp).
    void ensureProcessBuffers_ (int numSources, int numSamples);
    
    // ----------------------- Synchronisation primitives --------------------------
    /// Protects BRT rebuilds from concurrent access.
    juce::CriticalSection brtLock_;
    /// Protects convolution/delay resources against mid-process rebuilds.
    juce::SpinLock convLock_;

    /// Set when a parameter change requires a reconfiguration on the UI thread.
    std::atomic<bool> reconfigPending_ { false };
    
    // ------------------------------- Stages --------------------------------------
    /// Stage 1: multi-source convolution (mono IRs).
    ConvolutionStage convolution_;
    
    /// Per-source relative delays (simple linear interpolation is sufficient).
    std::vector<juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::Linear>> sourceDelays_;
    /// Target delay per source in samples (computed from layout radii).
    std::vector<float> delaySamples_;
    /// Speed of sound (m/s); used to convert distance to time.
    double speedOfSound_ = 343.0;
    
    // --------------------------- Master gain smoothing ---------------------------
    /// Master output gain in linear domain (smoothed to avoid clicks).
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> masterGainLin_;
    
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (HAWBinauralLabV2AudioProcessor)
};
