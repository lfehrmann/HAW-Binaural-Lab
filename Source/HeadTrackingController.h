#pragma once
#include <atomic>
#include <memory>
#include <thread>

// Forward declaration – kommt aus marlam:
class WebcamHeadTracker;

class HeadTrackingController
{
public:
    HeadTrackingController() = default;
    ~HeadTrackingController() { stop(); }

    bool start();   // init + Thread starten
    void stop();    // Thread beenden

    // Atomar lesbare Posen in Grad
    float yawDeg()   const { return yawDeg_.load(std::memory_order_relaxed); }
    float pitchDeg() const { return pitchDeg_.load(std::memory_order_relaxed); }
    float rollDeg()  const { return rollDeg_.load(std::memory_order_relaxed); }

private:
    static void quatToYPR_(const float q[4], float& yawDeg, float& pitchDeg, float& rollDeg);

    std::unique_ptr<WebcamHeadTracker> tracker_;
    std::atomic<bool> run_{ false };
    std::thread th_;

    std::atomic<float> yawDeg_{ 0.f };
    std::atomic<float> pitchDeg_{ 0.f };
    std::atomic<float> rollDeg_{ 0.f };
};
