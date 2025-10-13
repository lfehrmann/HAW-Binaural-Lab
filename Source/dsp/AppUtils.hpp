// AppUtils.hpp
// Small helpers to load HRTF and nearfield SOS data from SOFA files
// into BRT library objects.

#pragma once

#include <string>
#include <memory>
#include <BRTLibrary.h>

// Angle step (in degrees) used when resampling the HRTF grid inside the BRT reader
// Smaller values = finer grid, more processing time; larger values = coarser grid.
#define HRTFRESAMPLINGSTEP 15

// Utility class: provides simple, safe wrappers to load SOFA files and
// validate that their sample rate matches the engine's global settings.
class AppUtils
{
public:
    /** Load an HRTF SOFA file into a BRT HRTF service object.
        Verifies that the SOFA file sample rate matches the global parameters. */
    static bool LoadHRTFSofaFile (const std::string& filePath,
                                  std::shared_ptr<BRTServices::CHRTF> hrtf)
    {
        // Reader for SOFA files and access to the engine's global settings
        BRTReaders::CSOFAReader sofaReader;
        Common::CGlobalParameters globalParameters;

        // 1) Check the SOFA file's sample rate first
        const int sampleRateInSOFA = sofaReader.GetSampleRateFromSofa (filePath);
        if (sampleRateInSOFA == -1)
        {
            DBG("[AppUtils] Failed to get sample rate from HRTF SOFA file: " << filePath);
            return false; // File could not be read or has no valid sample rate
        }

        // 2) Reject files that do not match the current engine sample rate
        if (globalParameters.GetSampleRate() != sampleRateInSOFA)
        {
            DBG("[AppUtils] Sample rate mismatch in HRTF SOFA file: " << filePath
                << ", expected " << globalParameters.GetSampleRate()
                << ", got " << sampleRateInSOFA);
            return false;
        }

        // 3) Load HRTF data: using a fixed angular resampling step and nearest-point extrapolation
        const bool ok = sofaReader.ReadHRTFFromSofa (filePath,
                                                     hrtf,
                                                     HRTFRESAMPLINGSTEP,
                                                     BRTServices::TEXTRAPOLATION_METHOD::nearest_point);
        if (ok)
            DBG("[AppUtils] Loaded HRTF SOFA: " << filePath);

        return ok;
    }

    static bool LoadNearFieldSOSFilter (const std::string& filePath,
                                        std::shared_ptr<BRTServices::CSOSFilters> sosFilter)
    {
        // Reader for SOFA files and access to the engine's global settings
        BRTReaders::CSOFAReader sofaReader;
        Common::CGlobalParameters globalParameters;

        // 1) Validate the SOFA file's sample rate
        const int sampleRateInSOFA = sofaReader.GetSampleRateFromSofa (filePath);
        if (sampleRateInSOFA == -1)
        {
            DBG("[AppUtils] Failed to get sample rate from SOS SOFA file: " << filePath);
            return false;
        }

        // 2) Enforce same sample rate as the running engine
        if (globalParameters.GetSampleRate() != sampleRateInSOFA)
        {
            DBG("[AppUtils] Sample rate mismatch in SOS SOFA file: " << filePath
                << ", expected " << globalParameters.GetSampleRate()
                << ", got " << sampleRateInSOFA);
            return false;
        }

        // 3) Load nearfield compensation filters from the SOFA
        const bool ok = sofaReader.ReadSOSFiltersFromSofa (filePath, sosFilter);
        if (ok)
            DBG("[AppUtils] Loaded Nearfield SOS SOFA: " << filePath);

        return ok;
    }
};
