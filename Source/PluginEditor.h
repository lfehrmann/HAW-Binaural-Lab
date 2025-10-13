/*
  ==============================================================================
    PluginEditor.h
    Defines the graphical user interface for the HAW Binaural Lab plugin.
  ==============================================================================
*/

#pragma once

#include <JuceHeader.h>
#include "PluginProcessor.h"

//==============================================================================
//  The main editor class handles layout, styling, and user interaction
//  for all parameters and visual components of the plugin.
//==============================================================================
class HAWBinauralLabV2AudioProcessorEditor : public juce::AudioProcessorEditor
{
public:
    // Constructor: initializes the editor and connects it to the processor.
    explicit HAWBinauralLabV2AudioProcessorEditor (HAWBinauralLabV2AudioProcessor& processor);

    // Destructor: cleans up dynamically allocated resources.
    ~HAWBinauralLabV2AudioProcessorEditor() override;

    // Called when the window needs to be repainted (background, text, etc.).
    void paint (juce::Graphics&) override;

    // Called whenever the editor window is resized; recalculates component layout.
    void resized() override;

private:
    //==========================================================================
    // Helper functions for consistent component styling and positioning.

    // Styles a ComboBox (dropdown) with consistent visual parameters.
    static void styleCombo (juce::ComboBox& c);

    // Styles a ToggleButton (switch) for consistent look.
    static void styleToggle (juce::ToggleButton& b);

    // Styles a rotary Slider (knob) with given double-click reset value.
    static void styleKnob (juce::Slider& s, double dblClickValue);

    // Styles a text Label used as caption above controls.
    static void styleCaption (juce::Label& l, const juce::String& text);

    // Styles a large title label used for section headers.
    static void styleTitle (juce::Label& l, const juce::String& text);

    // Helper: positions a caption above a component.
    static void placeWithCaption (juce::Component& comp, juce::Label& caption,
                                  const juce::Rectangle<int>& area, int captionH);

    // Helper: positions a caption centered above a component.
    void placeWithCaptionCentered (juce::Component& comp, juce::Label& caption,
                                   const juce::Rectangle<int>& area, int captionH,
                                   int controlW = 36);

    //==========================================================================
    // Section titles (Room, BRT, HpTF, etc.)

    juce::Label titleLabel;   // Plugin name at the top.
    juce::Label roomTitle;    // "Room-Convolution" section title.
    juce::Label brtTitle;     // "Binaural Rendering" section title.
    juce::Label hptfTitle;    // "Headphone Compensation" section title.

    //==========================================================================
    // SECTION 2: Room-Convolution parameters.

    juce::ComboBox layoutCombo;          // Dropdown for selecting speaker layout.
    juce::Label    layoutCaption;        // Caption above layoutCombo.

    juce::ToggleButton roomBypassToggle; // Bypass switch for Room-Convolution stage.
    juce::Label        roomBypassCaption;

    juce::ToggleButton addDelayToggle;   // Switch to add measured delay between IRs.
    juce::Label        addDelayCaption;

    //==========================================================================
    // SECTION 3: Binaural Rendering parameters.

    juce::ComboBox hrtfCombo;            // Dropdown for selecting HRTF set.
    juce::Label    hrtfCaption;

    juce::ToggleButton brtBypassToggle;  // Bypass switch for BRT stage.
    juce::Label        brtBypassCaption;

    juce::ToggleButton brtInterpToggle;  // Enable/disable HRTF interpolation.
    juce::Label        brtInterpCaption;

    juce::ToggleButton brtITDToggle;     // Enable/disable ITD processing.
    juce::Label        brtITDCaption;

    juce::ToggleButton brtParallaxToggle;// Enable/disable parallax effect.
    juce::Label        brtParallaxCaption;

    juce::ToggleButton brtNearfieldToggle;// Enable/disable nearfield compensation.
    juce::Label        brtNearfieldCaption;

    //==========================================================================
    // SECTION 4: Headphone Compensation parameters.

    juce::ComboBox hptfCombo;            // Dropdown for selecting headphone compensation filter.
    juce::Label    hptfCaption;

    juce::ToggleButton hptfBypassToggle; // Bypass switch for HpTF stage.
    juce::Label        hptfBypassCaption;

    //==========================================================================
    // SECTION 5: Orientation and Master Gain parameters.

    juce::Slider yawKnob, pitchKnob, rollKnob, masterKnob; // Rotational controls and master gain.
    juce::Label  yawCaption, pitchCaption, rollCaption, masterCaption;

    //==========================================================================
    // Attachments: connect UI elements to parameter tree (APVTS).

    using ComboAtt  = juce::AudioProcessorValueTreeState::ComboBoxAttachment;
    using ButtonAtt = juce::AudioProcessorValueTreeState::ButtonAttachment;
    using SliderAtt = juce::AudioProcessorValueTreeState::SliderAttachment;

    std::unique_ptr<ComboAtt>  layoutAtt, hrtfAtt, hptfAtt;
    std::unique_ptr<ButtonAtt> roomBypassAtt, addDelayAtt;
    std::unique_ptr<ButtonAtt> brtBypassAtt, brtInterpAtt, brtITDAtt, brtParallaxAtt, brtNearfieldAtt;
    std::unique_ptr<ButtonAtt> hptfBypassAtt;
    std::unique_ptr<SliderAtt> yawAtt, pitchAtt, rollAtt, masterAtt;

    //==========================================================================
    // Reference to the associated audio processor instance.
    HAWBinauralLabV2AudioProcessor& audioProcessor;

    //==========================================================================
    // Utility for computing section bounds within the plugin window.
    juce::Rectangle<int> section (int index, int total,
                                  const juce::Rectangle<int>& bounds,
                                  int gap) const;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (HAWBinauralLabV2AudioProcessorEditor)
};
