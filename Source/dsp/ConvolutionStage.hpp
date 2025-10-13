// ConvolutionStage.hpp
#pragma once
#include <juce_dsp/juce_dsp.h>
#include <juce_audio_formats/juce_audio_formats.h>

// Handles Stage-1 mono IR convolution for an arbitrary number of sources.
// One JUCE convolution object per source, processed in-place on the source's mono buffer.
// Also provides optional energy (RMS) normalisation and per-source make-up gains.
class ConvolutionStage
{
public:
    // Prepare all active convolvers with the host's processing spec.
    void prepare (const juce::dsp::ProcessSpec& spec)
    {
        lastSpec_       = spec;
        sampleRate_     = spec.sampleRate;
        maxBlockSize_   = (uint32_t) spec.maximumBlockSize;
        maxNumChannels_ = (uint32_t) spec.numChannels;

        for (auto& c : convs_)
            if (c) c->prepare (spec);

        prepared_ = true;
    }

    // Clear internal states (IR tails, filters, etc.).
    void reset()
    {
        for (auto& c : convs_)
            if (c) c->reset();
    }

    // Enable/disable RMS energy normalisation when loading IRs.
    void setEnergyNormalisationEnabled (bool shouldNormalise) { energyNormalise_ = shouldNormalise; }

    // Create/remove per-source convolver instances according to the source count.
    // Newly created convolvers are prepared if prepare() has already been called.
    void setNumSources (size_t numSources)
    {
        convs_.resize (numSources);
        sourceGainLin_.resize (numSources, 1.0f); // default: unity gain per source

        for (auto& c : convs_)
            if (!c)
                c = std::make_unique<juce::dsp::Convolution>(
                        juce::dsp::Convolution::NonUniform{ static_cast<int>(partitionHint_) });

        if (prepared_)
            for (auto& c : convs_)
                if (c) c->prepare (lastSpec_);
    }

    // Optional caps for process configuration (not strictly required by JUCE).
    void setProcessLimits (uint32_t maxBlockSize, uint32_t maxNumChannels)
    {
        maxBlockSize_   = maxBlockSize;
        maxNumChannels_ = maxNumChannels;
    }

    // Hint for the non-uniform partition size (head partition length in samples).
    void setPartitionHint (size_t newHint) { partitionHint_ = newHint; }

    // --- Per-source fixed make-up gain (dB/linear) -----------------------------

    // Sets a make-up gain in dB for a given source.
    void setSourceGainDb (size_t sourceIndex, float gainDb)
    {
        if (sourceIndex >= sourceGainLin_.size()) return;
        sourceGainLin_[sourceIndex] = juce::Decibels::decibelsToGain (gainDb);
    }

    // Sets a make-up gain (linear) for a given source.
    void setSourceGainLin (size_t sourceIndex, float gainLin)
    {
        if (sourceIndex >= sourceGainLin_.size()) return;
        sourceGainLin_[sourceIndex] = gainLin;
    }

    // --- IR loading ------------------------------------------------------------

    // Loads a mono IR from a file (WAV/AIFF/etc.), using channel 0 if the file is multichannel.
    // Applies optional energy normalisation before handing the IR to JUCE's convolution.
    bool loadImpulseResponse (size_t sourceIndex,
                              const juce::File& file,
                              bool trim = false,
                              bool normalise = false)
    {
        if (sourceIndex >= convs_.size() || convs_[sourceIndex] == nullptr)
            return false;

        juce::AudioFormatManager fm;
        fm.registerBasicFormats();

        std::unique_ptr<juce::AudioFormatReader> reader (fm.createReaderFor (file));
        if (reader == nullptr)
            return false;

        const int numSamples = (int) reader->lengthInSamples;
        const int numCh      = (int) reader->numChannels;
        if (numSamples <= 0)
            return false;

        // Read full file into a temp buffer with its original channel count.
        juce::AudioBuffer<float> tmp (juce::jmax (1, numCh), numSamples);
        reader->read (&tmp, 0, numSamples, 0, true, true);

        // Extract mono (channel 0) – the convolver expects a mono IR per source.
        juce::AudioBuffer<float> mono (1, numSamples);
        mono.clear();
        mono.copyFrom (0, 0, tmp, 0, 0, numSamples);

        const double irSR = reader->sampleRate;
        return loadIR (sourceIndex, mono, irSR, trim, normalise);
    }

    // Loads a mono IR from a buffer. Optionally applies RMS energy normalisation.
    bool loadIR (size_t sourceIndex,
                 juce::AudioBuffer<float>& ir,
                 double irSampleRate,
                 bool trim = false,
                 bool normalise = false)
    {
        juce::ignoreUnused (normalise); // normalisation handled by energyNormalise_ below

        if (sourceIndex >= convs_.size() || convs_[sourceIndex] == nullptr)
            return false;

        // Optional: normalise IR energy (keeps average power consistent across IRs).
        if (energyNormalise_)
        {
            auto* d = ir.getWritePointer (0);
            const int n = ir.getNumSamples();

            double energy = 0.0;
            for (int i = 0; i < n; ++i)
                energy += (double) d[i] * (double) d[i];

            if (energy > 0.0)
            {
                const float s = (float) (1.0 / std::sqrt (energy));
                juce::FloatVectorOperations::multiply (d, s, n);
            }
        }

        // Load into JUCE convolution (mono IR, no extra trimming/normalising).
        convs_[sourceIndex]->loadImpulseResponse (std::move(ir),
                                                  irSampleRate,
                                                  juce::dsp::Convolution::Stereo::no,
                                                  trim ? juce::dsp::Convolution::Trim::no
                                                       : juce::dsp::Convolution::Trim::no,
                                                  juce::dsp::Convolution::Normalise::no);
        return true;
    }

    // --- Processing ------------------------------------------------------------

    // Processes a single source's mono block in place:
    //   IR convolution → per-source make-up gain.
    template <typename SampleType>
    void processSourceInPlace (size_t sourceIndex, juce::dsp::AudioBlock<SampleType>& monoBlock)
    {
        if (sourceIndex >= convs_.size() || convs_[sourceIndex] == nullptr)
            return;

        juce::dsp::ProcessContextReplacing<SampleType> ctx (monoBlock);
        convs_[sourceIndex]->process (ctx);

        if (sourceIndex < sourceGainLin_.size())
            monoBlock.multiplyBy (static_cast<SampleType> (sourceGainLin_[sourceIndex]));
    }

    // Returns the maximum latency (in samples) reported by any active convolver.
    // This is the worst-case delay to budget for when reporting overall latency.
    int getLatencySamples () const
    {
        int total = 0;
        for (auto& c : convs_)
            if (c) total = std::max (total, c->getLatency()); // max since sources run in parallel
        return total;
    }

private:
    // If true, IRs are RMS-normalised at load time to equalise perceived loudness.
    bool energyNormalise_ = true;

    // One convolution instance per source.
    std::vector<std::unique_ptr<juce::dsp::Convolution>> convs_;

    // Linear make-up gain per source (applied after convolution).
    std::vector<float> sourceGainLin_;

    // Cached prep info (for on-the-fly re-creation).
    double   sampleRate_      = 0.0;
    uint32_t maxBlockSize_    = 0;
    uint32_t maxNumChannels_  = 0;

    juce::dsp::ProcessSpec lastSpec_{};
    bool   prepared_      = false;
    size_t partitionHint_ = 1024; // head partition length for non-uniform partitioned convolution
};
