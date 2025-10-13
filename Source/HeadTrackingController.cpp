#include "HeadTrackingController.h"
#include "webcam-head-tracker.hpp" // aus marlam

#include <cmath>
#include <chrono>

static inline double rad2deg(double r) { return r * (180.0 / M_PI); }

void HeadTrackingController::quatToYPR_(const float q[4], float& yawDeg, float& pitchDeg, float& rollDeg)
{
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double siny_cosp = 2.0 * (w*y + z*x);
    const double cosy_cosp = 1.0 - 2.0 * (y*y + x*x);
    const double yaw = std::atan2(siny_cosp, cosy_cosp);             // yaw (um Y)

    const double sinp = 2.0 * (w*x - z*y);
    const double pitch = (std::abs(sinp) >= 1.0) ? std::copysign(M_PI/2.0, sinp) : std::asin(sinp); // um X

    const double sinr_cosp = 2.0 * (w*z + x*y);
    const double cosr_cosp = 1.0 - 2.0 * (z*z + x*x);
    const double roll = std::atan2(sinr_cosp, cosr_cosp);            // um Z

    yawDeg   =  static_cast<float>(rad2deg(yaw));
    pitchDeg = -static_cast<float>(rad2deg(pitch)); // oft hilfreiche Invertierung
    rollDeg  =  static_cast<float>(rad2deg(roll));
}

bool HeadTrackingController::start()
{
    if (run_.load()) return true;
    tracker_ = std::make_unique<WebcamHeadTracker>();
    if (!tracker_->initWebcam() || !tracker_->initPoseEstimator())
        return false;

    run_.store(true);
    th_ = std::thread([this]
    {
        while (run_.load())
        {
            if (!tracker_->isReady()) break;
            tracker_->getNewFrame();
            if (tracker_->computeHeadPose())
            {
                float q[4];
                tracker_->getHeadOrientation(q);
                float y,p,r;
                quatToYPR_(q, y, p, r);
                yawDeg_  .store(y, std::memory_order_relaxed);
                pitchDeg_.store(p, std::memory_order_relaxed);
                rollDeg_ .store(r, std::memory_order_relaxed);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15)); // ~60–30 Hz
        }
    });
    return true;
}

void HeadTrackingController::stop()
{
    run_.store(false);
    if (th_.joinable()) th_.join();
    tracker_.reset();
}
