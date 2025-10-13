#include "BrtConfiguration.hpp"
#include <cmath>

//------------------------------------------------------------------------------
// BrtConfiguration.cpp
// - Resolves resource paths (bundle/AppSupport)
// - Scans HRTF directories
// - Loads speaker layouts from JSON (cartesian or spherical)
// - Builds BRT runtime config (HRTF + optional nearfield SOS)
//------------------------------------------------------------------------------

namespace
{
    // Read a string property "key" from a var object into 'out'
    static bool readString (const juce::var& obj, const char* key, juce::String& out)
    {
        if (auto* o = obj.getDynamicObject())
        {
            auto v = o->getProperty (juce::Identifier (key));
            if (v.isString()) { out = v.toString(); return true; }
        }
        return false;
    }

    // Return a property "key" from a var object (void if missing)
    static juce::var getProp (const juce::var& obj, const char* key)
    {
        if (auto* o = obj.getDynamicObject())
            return o->getProperty (juce::Identifier (key));
        return {};
    }

    // Resolve a resource-relative file path against our resources/ folder
    // Fallback: ~/Library/Application Support/HAW Binaural Lab V2
    static juce::File resolveResourceRelative (const juce::String& rel)
    {
        auto exeRes = BRTConfiguration::getDefaultResourcesDir();
        if (exeRes.isDirectory())
        {
            auto f = exeRes.getChildFile (rel);
            if (f.existsAsFile()) return f;
        }
        auto app = BRTConfiguration::getAppSupportDir();
        auto f = app.getChildFile (rel);
        return f.existsAsFile() ? f : juce::File();
    }
}

// --------------------- Path resolution ---------------------

// Returns <bundle>/Contents/Resources/resources (macOS) or <exe>/resources (fallback)
juce::File BRTConfiguration::getDefaultResourcesDir()
{
    auto exeDir = juce::File::getSpecialLocation (juce::File::currentExecutableFile).getParentDirectory();
    // On macOS bundles: executable in .../Contents/MacOS, resources in .../Contents/Resources
    auto bundleRes = exeDir.getSiblingFile ("Resources");
    if (bundleRes.isDirectory())
        return bundleRes.getChildFile ("resources");

    // Fallback for non-bundled builds (standalone/tests)
    return exeDir.getChildFile ("resources");
}

// Returns ~/Library/Application Support/HAW Binaural Lab V2 (macOS)
juce::File BRTConfiguration::getAppSupportDir()
{
    auto appSupport = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
                        .getChildFile ("HAW Binaural Lab V2");
    return appSupport;
}

// Returns base/relative if it exists, else empty File
juce::File BRTConfiguration::childIfExists (const juce::File& base, const juce::String& relative)
{
    auto f = base.getChildFile (relative);
    return f.exists() ? f : juce::File();
}

// Prefer <Binary>/resources/hrtf, fallback to AppSupport/hrtf
juce::File BRTConfiguration::resolveHrtfDir()
{
    auto r = childIfExists (getDefaultResourcesDir(), "hrtf");
    if (r.isDirectory()) return r;
    r = childIfExists (getAppSupportDir(), "hrtf");
    return r.isDirectory() ? r : juce::File();
}

// Prefer <Binary>/resources/layouts, fallback to AppSupport/layouts
juce::File BRTConfiguration::resolveLayoutsDir()
{
    auto r = childIfExists (getDefaultResourcesDir(), "layouts");
    if (r.isDirectory()) return r;
    r = childIfExists (getAppSupportDir(), "layouts");
    return r.isDirectory() ? r : juce::File();
}

// --------------------- HRTF-Scan ---------------------

// Returns all *.sofa files from 'dir' as HrtfEntry list
juce::Array<HrtfEntry> BRTConfiguration::scanHrtfDirectory (const juce::File& dir)
{
    juce::Array<HrtfEntry> list;
    if (! dir.isDirectory()) return list;

    for (auto entry : juce::RangedDirectoryIterator (dir, false, "*.sofa", juce::File::findFiles))
    {
        auto f = entry.getFile();
        HrtfEntry e { f, f.getFileNameWithoutExtension() };
        list.add (e);
    }
    return list;
}

// Finds the index of a display name in an HRTF list, or -1
int BRTConfiguration::findHrtfIndexByName (const juce::Array<HrtfEntry>& list, const juce::String& name)
{
    for (int i = 0; i < list.size(); ++i)
        if (list[i].displayName == name) return i;
    return -1;
}

// --------------------- Layout-JSON ---------------------

// Read a numeric property (int or double) into 'out'
static bool readNumber (const juce::var& obj, const char* key, double& out)
{
    if (auto* o = obj.getDynamicObject())
    {
        auto v = o->getProperty (juce::Identifier (key));
        if (v.isDouble() || v.isInt())
        {
            out = (double) v;
            return true;
        }
    }
    return false;
}

// Build a transform from cartesian meters
Common::CTransform BRTConfiguration::makeCartesian (float x, float y, float z)
{
    Common::CTransform T;
    T.SetPosition (Common::CVector3 (x, y, z));
    return T;
}

// Build a transform from spherical degrees + radius in meters
Common::CTransform BRTConfiguration::makeSphericalDeg (double azDeg, double elDeg, float radiusM)
{
    const double az = juce::degreesToRadians (azDeg);
    const double el = juce::degreesToRadians (elDeg);
    const float  x = radiusM * std::cos (el) * std::cos (az);
    const float  y = radiusM * std::cos (el) * std::sin (az);
    const float  z = radiusM * std::sin (el);
    return makeCartesian (x, y, z);
}

// Parse a full speaker config list from a layout JSON file
// - Supports cartesian or spherical positions
// - Reads optional IR block (file, gain/delay)
// - Tolerant to host_channel types (int/double/string)
std::vector<SpeakerConfig> BRTConfiguration::loadSpeakerConfigFromJson (const juce::File& jsonFile, juce::String* errorOut)
{
    std::vector<SpeakerConfig> list;

    if (! jsonFile.existsAsFile())
    {
        if (errorOut) *errorOut = "Layout JSON not found: " + jsonFile.getFullPathName();
        return list;
    }

    auto content = jsonFile.loadFileAsString();
    auto v = juce::JSON::parse (content);
    if (v.isVoid() || ! v.isObject())
    {
        if (errorOut) *errorOut = "Invalid JSON (root object expected).";
        return list;
    }

    auto sources = getProp (v, "sources");
    if (! sources.isArray())
    {
        if (errorOut) *errorOut = "Missing 'sources' array.";
        return list;
    }

    auto* arr = sources.getArray();
    list.reserve ((size_t) arr->size());

    for (auto& item : *arr)
    {
        if (! item.isObject())
            continue;

        SpeakerConfig sc;
        sc.host_channel = -1; // explicit default
        readString (item, "id",    sc.id);
        readString (item, "label", sc.label);

        // host_channel: accept int/double/string, also allow "hostChannel"
        juce::var hv = getProp (item, "host_channel");
        if (hv.isVoid()) hv = getProp (item, "hostChannel"); // tolerant alias
        if (! hv.isVoid())
        {
            if (hv.isInt())          sc.host_channel = (int) hv;
            else if (hv.isDouble())  sc.host_channel = (int) (double) hv;
            else if (hv.isString())  sc.host_channel = juce::String (hv).getIntValue();
        }

        // role (optional)
        juce::String roleStr;
        if (readString (item, "role", roleStr))
            sc.role = roleStr;

        // Pose: either cartesian OR spherical
        double x=0, y=0, z=0, az=0, el=0, r=1.0;
        const bool hasXYZ = (readNumber (item, "x", x) && readNumber (item, "y", y) && readNumber (item, "z", z));
        const bool hasSph = (readNumber (item, "azimuth_deg", az) &&
                             readNumber (item, "elevation_deg", el) &&
                             readNumber (item, "radius_m", r));

        if (hasXYZ)
            sc.pose = makeCartesian ((float) x, (float) y, (float) z);
        else if (hasSph)
            sc.pose = makeSphericalDeg (az, el, (float) r);
        else
            continue; // skip invalid entry

        // IR block (optional): file path + optional per-source gain/delay
        auto ir = getProp (item, "ir");
        if (ir.isObject())
        {
            juce::String rel;
            if (readString (ir, "file", rel))
                sc.irFile = resolveResourceRelative (rel);

            double g=0, d=0;
            if (readNumber (ir, "gain_db", g))     sc.irGainDb    = (float) g;
            if (readNumber (ir, "delay_ms", d))    sc.irDelayMs   = (float) d;
            if (readNumber (ir, "delay_spls", d))  sc.irDelaySpls = (float) d;
        }

        // One-line parse log per source (handy during layout authoring)
        const auto& p = sc.pose.GetPosition();
        DBG("[cfg] id=" << sc.id
            << " host_channel=" << sc.host_channel
            << " pos=(" << p.x << "," << p.y << "," << p.z << ")"
            << " ir=" << (sc.irFile.existsAsFile() ? sc.irFile.getFileName().toStdString() : std::string("-")));

        list.push_back (std::move (sc));
    }
    
    return list;
}

// Extract only transforms from a SpeakerConfig vector
std::vector<Common::CTransform> BRTConfiguration::extractPoses (const std::vector<SpeakerConfig>& scs)
{
    std::vector<Common::CTransform> poses;
    poses.reserve (scs.size());
    for (const auto& s : scs)
        poses.push_back (s.pose);
    return poses;
}

// Lightweight loader: read only transforms (no IR metadata)
std::vector<Common::CTransform> BRTConfiguration::loadSpeakerLayoutFromJson (const juce::File& jsonFile, juce::String* errorOut)
{
    std::vector<Common::CTransform> poses;

    if (! jsonFile.existsAsFile())
    {
        if (errorOut) *errorOut = "Layout JSON not found: " + jsonFile.getFullPathName();
        return poses;
    }

    juce::String content = jsonFile.loadFileAsString();
    auto v = juce::JSON::parse (content);
    if (v.isVoid() || ! v.isObject())
    {
        if (errorOut) *errorOut = "Invalid JSON (root object expected).";
        return poses;
    }

    auto sources = getProp (v, "sources");
    if (! sources.isArray())
    {
        if (errorOut) *errorOut = "Missing 'sources' array.";
        return poses;
    }

    auto* arr = sources.getArray();
    poses.reserve ((size_t) arr->size());

    for (auto& item : *arr)
    {
        if (! item.isObject())
            continue;

        // Schema A: cartesian
        double x=0, y=0, z=0;
        bool hasXYZ = readNumber (item, "x", x) & readNumber (item, "y", y) & readNumber (item, "z", z);

        // Schema B: spherical (deg + meters)
        double az=0, el=0, r=1.0;
        bool hasSpherical = readNumber (item, "azimuth_deg", az) &
                            readNumber (item, "elevation_deg", el) &
                            readNumber (item, "radius_m", r);

        if (hasXYZ)
            poses.push_back (makeCartesian ((float)x, (float)y, (float)z));
        else if (hasSpherical)
            poses.push_back (makeSphericalDeg (az, el, (float) r));
        else
        {
            // skip malformed entry
        }
    }

    return poses;
}

// --------------------- BrtConfig / SOS ---------------------

// Choose a nearfield SOS file that matches the current sample rate (if available)
juce::File BRTConfiguration::sosPathFor (double sampleRate)
{
    auto res = getDefaultResourcesDir();
    auto app = getAppSupportDir();

    auto f441 = childIfExists (res, "sos/NearFieldCompensation_ILD_44100.sofa");
    if (! f441.existsAsFile()) f441 = childIfExists (app, "sos/NearFieldCompensation_ILD_44100.sofa");

    auto f480 = childIfExists (res, "sos/NearFieldCompensation_ILD_48000.sofa");
    if (! f480.existsAsFile()) f480 = childIfExists (app, "sos/NearFieldCompensation_ILD_48000.sofa");

    auto f960 = childIfExists (res, "sos/NearFieldCompensation_ILD_96000.sofa");
    if (! f960.existsAsFile()) f960 = childIfExists (app, "sos/NearFieldCompensation_ILD_96000.sofa");

    if (std::abs (sampleRate - 44100.0) < 1.0 && f441.existsAsFile()) return f441;
    if (std::abs (sampleRate - 48000.0) < 1.0 && f480.existsAsFile()) return f480;
    if (std::abs (sampleRate - 96000.0) < 1.0 && f960.existsAsFile()) return f960;
    return {};
}

// Build a BrtConfig from current selection (HRTF + layout + optional nearfield)
BrtConfig BRTConfiguration::makeConfig (double sampleRate,
                                        const juce::File& hrtfFile,
                                        const std::vector<Common::CTransform>& layout,
                                        bool enableNearfield)
{
    BrtConfig cfg;
    cfg.hrtfPath        = hrtfFile.getFullPathName().toStdString();
    cfg.enableNearfield = enableNearfield;

    if (enableNearfield)
    {
        auto sos = sosPathFor (sampleRate);
        if (sos.existsAsFile())
            cfg.sosPath = sos.getFullPathName().toStdString();
    }

    cfg.speakerLayout = layout; // small copy, fine here
    return cfg;
}
