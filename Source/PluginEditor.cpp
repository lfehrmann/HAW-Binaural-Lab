/*
  ==============================================================================
    PluginEditor.cpp
    GUI implementation for the HAW Binaural Lab plugin.
    - Creates controls, binds them to APVTS parameters, and lays them out.
  ==============================================================================
*/

#include "PluginEditor.h"
#include "PluginProcessor.h"

namespace
{
    // Populates a ComboBox from an APVTS choice parameter and syncs selection.
    void populateComboFromChoiceParam (juce::AudioProcessorValueTreeState& apvts,
                                       const juce::String& paramID,
                                       juce::ComboBox& box)
    {
        if (auto* p = dynamic_cast<juce::AudioParameterChoice*> (apvts.getParameter (paramID)))
        {
            box.clear (juce::dontSendNotification);
            for (int i = 0; i < p->choices.size(); ++i)
                box.addItem (p->choices[i], i + 1);

            // Select the current parameter choice
            box.setSelectedItemIndex (p->getIndex(), juce::dontSendNotification);
        }
    }
}

//==============================================================================
// Minimum window size (editor is resizable)
static constexpr int kMinW = 700;
static constexpr int kMinH = 700;

HAWBinauralLabV2AudioProcessorEditor::HAWBinauralLabV2AudioProcessorEditor (HAWBinauralLabV2AudioProcessor& p)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    // Enable resizing and set initial size
    setResizable (true, true);
    setResizeLimits (kMinW, kMinH, 4096, 4096);
    setSize (kMinW, kMinH);

    // --- Titles ---------------------------------------------------------------
    styleTitle (titleLabel, "HAW Binaural Lab - Prototype v0.9");
    addAndMakeVisible (titleLabel);

    styleTitle (roomTitle, "Stage 1: Room-Convolution");
    addAndMakeVisible (roomTitle);

    styleTitle (brtTitle, "Stage 2: Binaural Rendering");
    addAndMakeVisible (brtTitle);

    styleTitle (hptfTitle, "Stage 3: Headphone Compensation");
    addAndMakeVisible (hptfTitle);

    // --- SECTION 2: Room-Convolution (create attachments + fill combos) ------
    layoutAtt      = std::make_unique<ComboAtt>  (audioProcessor.apvts(), audioProcessor.id_layout(), layoutCombo);
    roomBypassAtt  = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_roomBypass(), roomBypassToggle);
    addDelayAtt    = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_addDelay(), addDelayToggle);
    populateComboFromChoiceParam (audioProcessor.apvts(), audioProcessor.id_layout(), layoutCombo);

    // --- SECTION 3: Binaural Rendering ---------------------------------------
    hrtfAtt        = std::make_unique<ComboAtt>  (audioProcessor.apvts(), audioProcessor.id_hrtf(), hrtfCombo);
    brtBypassAtt   = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_brtBypass(), brtBypassToggle);
    brtInterpAtt   = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_brtInterpolation(), brtInterpToggle);
    brtITDAtt      = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_brtITD(), brtITDToggle);
    brtParallaxAtt = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_brtParallax(), brtParallaxToggle);
    brtNearfieldAtt= std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_brtNearfield(), brtNearfieldToggle);
    populateComboFromChoiceParam (audioProcessor.apvts(), audioProcessor.id_hrtf(), hrtfCombo);

    // --- SECTION 4: Headphone Compensation -----------------------------------
    hptfAtt        = std::make_unique<ComboAtt>  (audioProcessor.apvts(), audioProcessor.id_hptf(), hptfCombo);
    hptfBypassAtt  = std::make_unique<ButtonAtt> (audioProcessor.apvts(), audioProcessor.id_hptfBypass(), hptfBypassToggle);
    populateComboFromChoiceParam (audioProcessor.apvts(), audioProcessor.id_hptf(), hptfCombo);
    
    // --- SECTION 5: Orientation + Master -------------------------------------
    yawAtt         = std::make_unique<SliderAtt> (audioProcessor.apvts(), audioProcessor.id_yaw(),          yawKnob);
    pitchAtt       = std::make_unique<SliderAtt> (audioProcessor.apvts(), audioProcessor.id_pitch(),        pitchKnob);
    rollAtt        = std::make_unique<SliderAtt> (audioProcessor.apvts(), audioProcessor.id_roll(),         rollKnob);
    masterAtt      = std::make_unique<SliderAtt> (audioProcessor.apvts(), audioProcessor.id_masterGainDb(), masterKnob);

    // --- Make components visible + style + captions --------------------------
    // SECTION 2: Room
    styleCombo  (layoutCombo);                 addAndMakeVisible (layoutCombo);
    styleToggle (roomBypassToggle);            addAndMakeVisible (roomBypassToggle);
    styleToggle (addDelayToggle);              addAndMakeVisible (addDelayToggle);

    styleCaption (layoutCaption,      "Room Layout");     addAndMakeVisible (layoutCaption);
    styleCaption (roomBypassCaption,  "Bypass");          addAndMakeVisible (roomBypassCaption);
    styleCaption (addDelayCaption,    "Add Delay");       addAndMakeVisible (addDelayCaption);

    // SECTION 3: BRT
    styleCombo  (hrtfCombo);                   addAndMakeVisible (hrtfCombo);
    styleToggle (brtBypassToggle);             addAndMakeVisible (brtBypassToggle);
    styleToggle (brtInterpToggle);             addAndMakeVisible (brtInterpToggle);
    styleToggle (brtITDToggle);                addAndMakeVisible (brtITDToggle);
    styleToggle (brtParallaxToggle);           addAndMakeVisible (brtParallaxToggle);
    styleToggle (brtNearfieldToggle);          addAndMakeVisible (brtNearfieldToggle);

    styleCaption (hrtfCaption,        "HRTF");            addAndMakeVisible (hrtfCaption);
    styleCaption (brtBypassCaption,   "Bypass");          addAndMakeVisible (brtBypassCaption);
    styleCaption (brtInterpCaption,   "Interpolation");   addAndMakeVisible (brtInterpCaption);
    styleCaption (brtITDCaption,      "ITD");             addAndMakeVisible (brtITDCaption);
    styleCaption (brtParallaxCaption, "Parallax");        addAndMakeVisible (brtParallaxCaption);
    styleCaption (brtNearfieldCaption,"Nearfield");       addAndMakeVisible (brtNearfieldCaption);

    // SECTION 4: HpTF
    styleCombo  (hptfCombo);                    addAndMakeVisible (hptfCombo);
    styleToggle (hptfBypassToggle);             addAndMakeVisible (hptfBypassToggle);

    styleCaption (hptfCaption,       "HpTF");             addAndMakeVisible (hptfCaption);
    styleCaption (hptfBypassCaption, "Bypass");           addAndMakeVisible (hptfBypassCaption);

    // SECTION 5: Orientation + Master
    styleKnob (yawKnob,    0.0);               addAndMakeVisible (yawKnob);
    styleKnob (pitchKnob,  0.0);               addAndMakeVisible (pitchKnob);
    styleKnob (rollKnob,   0.0);               addAndMakeVisible (rollKnob);
    styleKnob (masterKnob, 0.0);               addAndMakeVisible (masterKnob);

    styleCaption (yawCaption,     "Yaw");               addAndMakeVisible (yawCaption);
    styleCaption (pitchCaption,   "Pitch");             addAndMakeVisible (pitchCaption);
    styleCaption (rollCaption,    "Roll");              addAndMakeVisible (rollCaption);
    styleCaption (masterCaption,  "Master Gain");       addAndMakeVisible (masterCaption);
}

HAWBinauralLabV2AudioProcessorEditor::~HAWBinauralLabV2AudioProcessorEditor() = default;

//==============================================================================
// Paints background and simple section separators.
void HAWBinauralLabV2AudioProcessorEditor::paint (juce::Graphics& g)
{
    auto b = getLocalBounds();

    // Background
    g.fillAll (juce::Colours::black.withAlpha (0.92f));

    // Subtle separators between sections
    g.setColour (juce::Colours::white.withAlpha (0.08f));
    const int gap = 8;
    for (int i = 1; i < 5; ++i)
    {
        auto r = section (i, 5, b.reduced (16), gap);
        g.fillRect (r.removeFromTop (1));
    }
}

// Returns the rectangle for a given section index within bounds (with vertical gaps).
juce::Rectangle<int> HAWBinauralLabV2AudioProcessorEditor::section (int index, int total,
                                                                    const juce::Rectangle<int>& bounds, int gap) const
{
    jassert (index >= 0 && index < total);
    const int hGapTotal = gap * (total - 1);
    const int h = (bounds.getHeight() - hGapTotal) / total;

    juce::Rectangle<int> r = bounds;
    r.setHeight (h);
    r.setY (bounds.getY() + index * (h + gap));
    return r;
}

//==============================================================================
// Lays out all components when the editor is resized.
void HAWBinauralLabV2AudioProcessorEditor::resized()
{
    auto b = getLocalBounds().reduced (16);
    const int gap = 10;

    // Compute section rectangles
    auto header   = section (0, 5, b, gap);
    auto roomSec  = section (1, 5, b, gap);
    auto brtSec   = section (2, 5, b, gap);
    auto hptfSec  = section (3, 5, b, gap);
    auto ctrlSec  = section (4, 5, b, gap);

    // --- Header (plugin title) ------------------------------------------------
    titleLabel.setBounds (header);

    // Place section titles at top-left of each section
    const int titleH = 22;
    auto titleRoom = roomSec.removeFromTop (titleH);
    roomTitle.setBounds (titleRoom.removeFromLeft (roomSec.getWidth()));
    auto titleBrt = brtSec.removeFromTop (titleH);
    brtTitle.setBounds (titleBrt.removeFromLeft (brtSec.getWidth()));
    auto titleHptf = hptfSec.removeFromTop (titleH);
    hptfTitle.setBounds (titleHptf.removeFromLeft (hptfSec.getWidth()));

    // ------- SECTION 2: Room-Convolution -------------------------------------
    {
        const int captionH = 16;
        auto inner = roomSec.reduced (8);

        // Left: Layout Combo (narrower column)
        auto left = inner.removeFromLeft (juce::jlimit (140, 220, inner.getWidth() / 4));
        placeWithCaption (layoutCombo, layoutCaption, left, captionH);

        // Right: two toggles (right-to-left)
        auto right = inner;
        const int cellW = juce::jmax (110, right.getWidth() / 6);

        auto cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (addDelayToggle,   addDelayCaption,   cellR, captionH, 36);
        
        cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (roomBypassToggle, roomBypassCaption, cellR, captionH, 36);
    }

    // ------- SECTION 3: Binaural Rendering -----------------------------------
    {
        const int captionH = 16;
        auto inner = brtSec.reduced (8);

        // Left: HRTF Combo (narrower column)
        auto left = inner.removeFromLeft (juce::jlimit (140, 220, inner.getWidth() / 4));
        placeWithCaption (hrtfCombo, hrtfCaption, left, captionH);

        // Right: five toggles (right-to-left)
        auto right = inner;
        const int cellW = juce::jmax (100, right.getWidth() / 8);

        auto cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (brtNearfieldToggle, brtNearfieldCaption, cellR, captionH, 36);

        cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (brtParallaxToggle,  brtParallaxCaption,  cellR, captionH, 36);

        cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (brtITDToggle,       brtITDCaption,       cellR, captionH, 36);

        cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (brtInterpToggle,    brtInterpCaption,    cellR, captionH, 36);

        cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (brtBypassToggle,    brtBypassCaption,    cellR, captionH, 36);
    }
    
    // ------- SECTION 4: HpTF -------------------------------------------------
    {
        const int captionH = 16;
        auto inner = hptfSec.reduced (8);

        // Left: HpTF Combo (narrower column)
        auto left = inner.removeFromLeft (juce::jlimit (140, 220, inner.getWidth() / 4));
        placeWithCaption (hptfCombo, hptfCaption, left, captionH);

        // Right: one toggle
        auto right = inner;
        const int cellW = juce::jmax (110, right.getWidth() / 6);
        auto cellR = right.removeFromRight (cellW);
        placeWithCaptionCentered (hptfBypassToggle, hptfBypassCaption, cellR, captionH, 36);
    }

    // ------- SECTION 5: Orientation + Master ---------------------------------
    {
        const int captionH = 16;
        auto inner = ctrlSec.reduced (8);

        // Left block: Yaw, Pitch, Roll (3 knobs)
        auto left = inner.removeFromLeft (juce::roundToInt (inner.getWidth() * 0.78f));

        // Helper to place a rotary knob + caption with enough height for TextBoxBelow
        auto placeKnob = [] (juce::Slider& s, juce::Label& caption,
                             juce::Rectangle<int> cell, int captionHeight)
        {
            // Caption at the top
            auto r = cell;
            caption.setBounds (r.removeFromTop (captionHeight));

            // Reserve room for knob + text box below
            const int textBoxH  = 18;   // matches styleKnob(..., TextBoxBelow, ..., 18)
            const int spacing   = 4;    // gap between knob and text box
            auto avail = r.reduced (2);

            // Knob diameter limited by cell width and height minus text box
            const int knobDia = juce::jlimit (32, 512, juce::jmin (avail.getWidth(),
                                                                   avail.getHeight() - (textBoxH + spacing)));

            // Vertically center total (knob + spacing + text)
            const int totalH = knobDia + spacing + textBoxH;
            const int sx = avail.getX() + (avail.getWidth() - knobDia) / 2;
            const int sy = avail.getY() + (avail.getHeight() - totalH) / 2;

            s.setBounds (sx, sy, knobDia, totalH);
        };

        // Three equally sized cells for yaw/pitch/roll
        auto row = left;
        const int colW = juce::jmax (160, row.getWidth() / 3 - 6);

        auto c = row.removeFromLeft (colW);
        placeKnob (yawKnob,   yawCaption,   c, captionH);
        row.removeFromLeft (8);

        c = row.removeFromLeft (colW);
        placeKnob (pitchKnob, pitchCaption, c, captionH);
        row.removeFromLeft (8);

        c = row.removeFromLeft (colW);
        placeKnob (rollKnob,  rollCaption,  c, captionH);

        // Right block: Master knob (own column)
        auto right = inner;
        const int masterW = juce::jmax (120, right.getWidth() / 6);
        auto m = right.removeFromRight (masterW);
        placeKnob (masterKnob, masterCaption, m, captionH);
    }
}

// --- Styling helpers ----------------------------------------------------------

// Consistent ComboBox look (centered text, non-editable)
void HAWBinauralLabV2AudioProcessorEditor::styleCombo (juce::ComboBox& c)
{
    c.setJustificationType (juce::Justification::centred);
    c.setTextWhenNothingSelected ("(select)");
    c.setEditableText (false);
    c.setLookAndFeel (nullptr);
    c.setColour (juce::ComboBox::textColourId, juce::Colours::white.withAlpha (0.9f));
}

// ToggleButton defaults (click toggles state)
void HAWBinauralLabV2AudioProcessorEditor::styleToggle (juce::ToggleButton& b)
{
    b.setClickingTogglesState (true);
}

// Rotary slider style with TextBoxBelow and double-click reset
void HAWBinauralLabV2AudioProcessorEditor::styleKnob (juce::Slider& s, double dblClickValue)
{
    s.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    s.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 60, 18);
    s.setDoubleClickReturnValue (true, dblClickValue);
}

// Caption style (centered, readable on dark background)
void HAWBinauralLabV2AudioProcessorEditor::styleCaption (juce::Label& l, const juce::String& text)
{
    l.setText (text, juce::dontSendNotification);
    l.setJustificationType (juce::Justification::centred);
    l.setColour (juce::Label::textColourId, juce::Colours::white.withAlpha (0.9f));
}

// Section title style (bold, larger font)
void HAWBinauralLabV2AudioProcessorEditor::styleTitle (juce::Label& l, const juce::String& text)
{
    l.setText (text, juce::dontSendNotification);
    l.setJustificationType (juce::Justification::centred);
    l.setColour (juce::Label::textColourId, juce::Colours::white);
    l.setFont (juce::Font (18.0f, juce::Font::bold));
}

// Places a control with a caption above it, keeping a compact control height.
void HAWBinauralLabV2AudioProcessorEditor::placeWithCaption (juce::Component& comp, juce::Label& caption,
                                                             const juce::Rectangle<int>& area, int captionH)
{
    auto r = area;
    caption.setBounds (r.removeFromTop (captionH));

    // Compact control height; vertically centered
    const int controlH = 22;
    auto cr = r;
    cr.setY (r.getY() + (r.getHeight() - controlH) / 2);
    cr.setHeight (controlH);
    comp.setBounds (cr.reduced (0, 2));
}

// Centers a small control within the cell and centers the caption above it.
void HAWBinauralLabV2AudioProcessorEditor::placeWithCaptionCentered (juce::Component& comp,
                                                                     juce::Label& caption,
                                                                     const juce::Rectangle<int>& area,
                                                                     int captionH,
                                                                     int controlW)
{
    auto r = area;
    const int controlH = 22;

    // Control rect: centered in the cell
    juce::Rectangle<int> cr = r;
    cr.setWidth  (juce::jmin (controlW, r.getWidth()));
    cr.setX      (r.getX() + (r.getWidth()  - cr.getWidth())  / 2);

    // Leave space for caption above, then vertically center the control
    const int controlAreaY  = r.getY() + captionH;
    const int controlAreaH  = juce::jmax (0, r.getHeight() - captionH);
    cr.setY      (controlAreaY + (controlAreaH - controlH) / 2);
    cr.setHeight (controlH);
    comp.setBounds (cr);

    // Caption uses full cell width and centered text
    juce::Rectangle<int> capR (area.getX(), area.getY(), area.getWidth(), captionH);
    caption.setJustificationType (juce::Justification::centred);
    caption.setBounds (capR);
}
