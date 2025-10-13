//------------------------------------------------------------------------------
// BRTConfiguration
// Utility for resolving resource locations, scanning HRTFs, and loading
// speaker-layout JSON files into runtime structures used by the pipeline.
//------------------------------------------------------------------------------

#pragma once
#include <JuceHeader.h>
#include "BrtPipeline.h"  // BrtConfig, Common::CTransform
#include <vector>

// Describes a single HRTF candidate found on disk
struct HrtfEntry
{
    juce::File  file;         // absolute file path to the HRTF (typically .sofa)
    juce::String displayName; // user-facing label (e.g. filename without extension)
};

// Describes one loudspeaker/source entry as parsed from a layout JSON
struct SpeakerConfig
{
    Common::CTransform pose;   // 3D pose of the source (position + orientation)
    juce::String       id;     // stable identifier (optional, if provided in JSON)
    juce::String       label;  // display/debug name (optional)

    // Host-channel routing: if >= 0, take audio from this 0-based host input
    int                host_channel { -1 }; // -1 means "not specified"
    juce::String       role;    // semantic hint like "left", "right" (optional)

    // Mono IR metadata used by Stage 1 convolution (optional fields)
    juce::File         irFile;       // absolute path to the mono IR file
    float              irGainDb   { 0.0f }; // fixed gain offset applied to this source
    float              irDelayMs  { 0.0f }; // optional pre-alignment delay in milliseconds
    float              irDelaySpls{ 0.0f }; // same delay in samples (if precomputed)
};

class BRTConfiguration
{
public:
    // ---- Resource roots -----------------------------------------------------
    // Resolves standard resource paths inside the plugin bundle or in
    // ~/Library/Application Support/<PluginName> for user-provided content.
    static juce::File getDefaultResourcesDir();            // <Binary>/resources
    static juce::File getAppSupportDir();                  // ~/Library/Application Support/<PluginName>
    static juce::File resolveHrtfDir();                    // resources/hrtf (with fallback to App Support)
    static juce::File resolveLayoutsDir();                 // resources/layouts (with fallback)

    // ---- HRTF discovery -----------------------------------------------------
    // Scans a directory for HRTF files and returns entries with display labels.
    static juce::Array<HrtfEntry> scanHrtfDirectory (const juce::File& dir);
    // Finds an HRTF index by display name (returns -1 if not found).
    static int findHrtfIndexByName (const juce::Array<HrtfEntry>& list, const juce::String& name);

    // ---- Layout loading -----------------------------------------------------
    // Parses a JSON layout into a rich list of SpeakerConfig (pose + IR info).
    static std::vector<SpeakerConfig> loadSpeakerConfigFromJson (const juce::File& jsonFile,
                                                                juce::String* errorOut = nullptr);

    // Helper: extracts only the pose transforms (used by the BRT pipeline).
    static std::vector<Common::CTransform> extractPoses (const std::vector<SpeakerConfig>& scs);

    // Reduced API: loads only poses directly from JSON; accepts cartesian
    // (x,y,z in meters) or spherical (azimuth_deg, elevation_deg, radius_m).
    static std::vector<Common::CTransform> loadSpeakerLayoutFromJson (const juce::File& jsonFile,
                                                                      juce::String* errorOut = nullptr);

    // Builds a BrtConfig from the current sample rate, chosen HRTF, and layout;
    // nearfield can be enabled to attach SOS filters later.
    static BrtConfig makeConfig (double sampleRate,
                                 const juce::File& hrtfFile,
                                 const std::vector<Common::CTransform>& layout,
                                 bool enableNearfield = false);

    // Returns a SOS filter file (if available) that matches the given SR.
    static juce::File sosPathFor (double sampleRate);

private:
    // ---- Small helpers (internal) ------------------------------------------
    static juce::File childIfExists (const juce::File& base, const juce::String& relative); // base/relative if present
    static Common::CTransform makeCartesian (float x, float y, float z);    // pose from XYZ meters
    static Common::CTransform makeSphericalDeg (double azDeg, double elDeg, float radiusM); // pose from spherical deg
};
