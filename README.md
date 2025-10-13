HAW Binaural Lab – Binaural Convolution Plugin

HAW Binaural Lab is a modular, extensible binaural convolution plugin designed to simulate multichannel loudspeaker setups over headphones.
It uses measured impulse responses and applies HRTF-based binauralization for realistic spatial rendering.

⸻

Features
- Modular architecture with JSON-based configuration
- Support for user-defined speaker layouts, HRTFs, impulse responses, and headphone transfer functions (HpTFs)
- Easily extendable folder structure – simply drop new files into the plugin package
- Built with JUCE and the BRT Library for binaural processing

⸻

Requirements

To build the plugin from source:
- JUCE 8 (or later)
- BRT Library (available at https://github.com/GrupoDiana/BRTLibrary)
- Integrate BRT via your project’s Header Search Paths or CMake include directories.

⸻

macOS Release

A precompiled macOS .vst3 build is available under the Releases section.

Installation:
	1.	Download and unzip the release archive.
	2.	Move the .vst3 file to your local plugin directory:

~/Library/Audio/Plug-Ins/VST3/


	3.	Open your DAW — the plugin will appear as HAW Binaural Lab.

Customization:
- Right-click the plugin in Finder → Show Package Contents.
- Navigate to Contents/Resources/resources
- Inside the opened folder, you can add your own:
- layouts/ (speaker configurations)
- hrtfs/
- irs/ (impulse responses)
- hptf/ (headphone transfer functions)
- These files are automatically recognized the next time you load the plugin.

⸻

License

This repository contains only the plugin source code and public resources.
The Steinberg VST3 SDK and BRT Library are not included and must be obtained separately.

⸻
