#include "event_manager.h"
#include "event_logger.h"
#include "vision_client.h"
#include "time_utils.h"

#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <random>

using json = nlohmann::json;

namespace hms {

EventManager::EventManager(std::shared_ptr<BufferService> buffer_service,
                           std::shared_ptr<hms::MqttClient> mqtt,
                           std::shared_ptr<hms::DbPool> db,
                           std::shared_ptr<GpuCoordinator> gpu_coord,
                           const hms::AppConfig& config)
    : buffer_service_(std::move(buffer_service))
    , mqtt_(std::move(mqtt))
    , db_(std::move(db))
    , gpu_coord_(std::move(gpu_coord))
    , config_(config)
{
}

EventManager::~EventManager() {
    stop();
}

void EventManager::start() {
    running_ = true;

    if (!mqtt_) {
        spdlog::warn("EventManager: no MQTT client, motion events disabled");
        return;
    }

    // Register the subscriptions even when the broker is not reachable yet
    // (e.g. the service started before the network was up at boot). The
    // MqttClient keeps them and (re)subscribes on every connect.
    if (!mqtt_->isConnected()) {
        spdlog::warn("EventManager: MQTT not connected yet, subscriptions will be made on connect");
    }

    // Subscribe to motion start/stop topics
    std::vector<std::string> topics = {
        "camera/event/motion/start",
        "camera/event/motion/stop",
    };

    mqtt_->subscribe(topics, [this](const std::string& topic, const std::string& payload) {
        if (!running_) return;

        try {
            auto msg = json::parse(payload);
            std::string camera_id = msg.value("camera_id", "");
            if (camera_id.empty()) {
                spdlog::warn("EventManager: received message with no camera_id on {}", topic);
                return;
            }

            if (topic == "camera/event/motion/start") {
                int post_roll = msg.value("post_roll_seconds", 5);
                onMotionStart(camera_id, post_roll);
            } else if (topic == "camera/event/motion/stop") {
                onMotionStop(camera_id);
            }
        } catch (const json::exception& e) {
            spdlog::error("EventManager: failed to parse MQTT payload on {}: {}", topic, e.what());
        }
    }, 1);

    spdlog::info("EventManager: started, listening for motion events");
}

void EventManager::stop() {
    running_ = false;

    std::vector<std::thread> threads_to_join;
    {
        std::lock_guard lock(events_mutex_);
        for (auto& [cam_id, event] : active_events_) {
            event->stop_requested = true;
        }
        // Move all threads out so we can join without holding the lock
        for (auto& [cam_id, event] : active_events_) {
            if (event->thread.joinable()) {
                threads_to_join.push_back(std::move(event->thread));
            }
        }
        active_events_.clear();

        // Also collect orphaned threads
        for (auto& t : orphaned_threads_) {
            if (t.joinable()) {
                threads_to_join.push_back(std::move(t));
            }
        }
        orphaned_threads_.clear();
    }

    // Join all threads without holding the mutex
    for (auto& t : threads_to_join) {
        t.join();
    }
    spdlog::info("EventManager: stopped");
}

size_t EventManager::activeEventCount() const {
    std::lock_guard lock(events_mutex_);
    return active_events_.size();
}

void EventManager::setPaused(const std::string& camera_id, bool paused) {
    std::lock_guard lock(paused_mutex_);
    paused_cameras_[camera_id] = paused;
    spdlog::info("EventManager: camera {} {}", camera_id, paused ? "PAUSED" : "RESUMED");
}

bool EventManager::isPaused(const std::string& camera_id) const {
    std::lock_guard lock(paused_mutex_);
    auto it = paused_cameras_.find(camera_id);
    return it != paused_cameras_.end() && it->second;
}

std::unordered_map<std::string, bool> EventManager::getAllPausedStates() const {
    std::lock_guard lock(paused_mutex_);
    return paused_cameras_;
}

void EventManager::onMotionStart(const std::string& camera_id, int post_roll_seconds) {
    // Check if camera is paused — discard motion event
    if (isPaused(camera_id)) {
        spdlog::info("EventManager: ignoring motion for paused camera {}", camera_id);
        return;
    }

    // Join any previously orphaned threads (non-blocking if they've finished)
    joinOrphanedThreads();

    {
        std::lock_guard lock(events_mutex_);

        // If an event is already running for this camera, ignore the new one
        auto it = active_events_.find(camera_id);
        if (it != active_events_.end()) {
            spdlog::info("EventManager: ignoring motion start for {} (event {} already active)",
                         camera_id, it->second->event_id);
            return;
        }

        // Spawn new event thread
        auto event = std::make_unique<ActiveEvent>();
        event->event_id = generateEventId();
        auto* event_ptr = event.get();
        auto eid = event->event_id;
        event->thread = std::thread([this, camera_id, post_roll_seconds, event_ptr, eid]() {
            processEvent(camera_id, post_roll_seconds, eid);
            event_ptr->running = false;
        });

        active_events_[camera_id] = std::move(event);
    }

    spdlog::info("EventManager: motion start for {}", camera_id);
}

void EventManager::onMotionStop(const std::string& camera_id) {
    std::lock_guard lock(events_mutex_);

    auto it = active_events_.find(camera_id);
    if (it != active_events_.end()) {
        it->second->stop_requested = true;
        spdlog::info("EventManager: motion stop for {}", camera_id);
    }
}

void EventManager::joinOrphanedThreads() {
    std::vector<std::thread> to_join;
    {
        std::lock_guard lock(events_mutex_);
        // Collect only threads that have finished (non-blocking check)
        std::vector<std::thread> still_running;
        for (auto& t : orphaned_threads_) {
            if (t.joinable()) {
                // Try detaching instead of blocking — these threads have
                // timeouts on all operations and will finish on their own.
                t.detach();
            }
        }
        orphaned_threads_.clear();
    }
}

void EventManager::processEvent(const std::string& camera_id, int post_roll_seconds,
                                const std::string& event_id) {
    auto prefix = mqtt_ ? mqtt_->topicPrefix() : "yolo_detection";

    spdlog::info("EventManager: processing event {} for {}", event_id, camera_id);

    // Find this event's stop flag
    ActiveEvent* my_event = nullptr;
    {
        std::lock_guard lock(events_mutex_);
        auto it = active_events_.find(camera_id);
        if (it != active_events_.end()) {
            my_event = it->second.get();
        }
    }
    if (!my_event) return;

    // Scope guard: always remove ourselves from active_events_ on exit,
    // regardless of early returns, so the camera can accept new events.
    auto cleanup = std::shared_ptr<void>(nullptr, [&](void*) {
        std::lock_guard lock(events_mutex_);
        auto it = active_events_.find(camera_id);
        if (it != active_events_.end() && it->second->event_id == event_id) {
            if (it->second->thread.joinable()) {
                it->second->thread.detach();
            }
            active_events_.erase(it);
        }
    });

    // 1. Get camera buffer and detection engine
    auto buffer = buffer_service_->getCameraBuffer(camera_id);
    if (!buffer) {
        spdlog::error("EventManager: no buffer for camera {}", camera_id);
        return;
    }
    // Retries the model load if it failed earlier (e.g. CUDA not ready at boot)
    auto engine = buffer_service_->ensureDetectionEngine();

    // Signal GPU coordinator — abort any periodic moondream inference so
    // Ollama can evict moondream and free VRAM for YOLO
    if (gpu_coord_) {
        gpu_coord_->eventStarted();
        spdlog::debug("EventManager: [{}] GPU coordinator signaled — event started", camera_id);
    }

    // Load YOLO onto GPU for this motion event
    if (engine) {
        engine->load();
    }

    // 3. Get preroll frames — deep-copy pixels and release pool references immediately
    std::vector<std::shared_ptr<FrameData>> preroll_frames;
    {
        auto pool_frames = buffer->getBuffer();
        preroll_frames.reserve(pool_frames.size());
        for (const auto& pf : pool_frames) {
            if (!pf) continue;
            auto copy = std::make_shared<FrameData>();
            copy->pixels = pf->pixels;  // deep copy
            copy->width = pf->width;
            copy->height = pf->height;
            copy->stride = pf->stride;
            copy->timestamp = pf->timestamp;
            copy->frame_number = pf->frame_number;
            preroll_frames.push_back(std::move(copy));
        }
        // pool_frames destroyed here — shared_ptrs returned to pool
    }
    spdlog::info("EventManager: {} preroll frames for {}", preroll_frames.size(), camera_id);

    // 4. Determine frame dimensions from preroll or latest frame
    int width = 0, height = 0;
    for (const auto& f : preroll_frames) {
        if (f && f->width > 0) { width = f->width; height = f->height; break; }
    }
    if (width == 0) {
        auto latest = buffer->getLatestFrame();
        if (latest) { width = latest->width; height = latest->height; }
    }
    if (width == 0) {
        spdlog::error("EventManager: no frames available for {}", camera_id);
        return;
    }

    // 5. Start recorder with preroll
    EventRecorder recorder;
    int fps = config_.buffer.fps > 0 ? config_.buffer.fps : 10;
    std::string events_dir = config_.timeline.events_dir;
    if (!recorder.start(camera_id, preroll_frames, width, height, fps, events_dir)) {
        spdlog::error("EventManager: failed to start recorder for {}", camera_id);
        return;
    }

    // Preroll written to recorder — release copies to free memory
    preroll_frames.clear();

    // 6. Run detection on preroll is already done via recorder.
    //    Now detect during live phase only.
    std::vector<Detection> all_detections;
    std::unique_ptr<FrameData> best_frame;  // owned copy, not pool ref
    float best_confidence = 0.0f;
    std::vector<Detection> best_detections;
    bool early_notification_sent = false;  // track if we already sent immediate MQTT
    std::string early_snapshot_path;       // snapshot saved at first detection (for LLaVA)
    std::thread llava_thread;              // LLaVA runs in parallel with recording
    std::string llava_context;             // result from LLaVA thread
    bool llava_valid = false;

    // Get camera-specific config
    float conf_threshold = static_cast<float>(config_.detection.confidence_threshold);
    float iou_threshold = static_cast<float>(config_.detection.iou_threshold);
    std::vector<std::string> filter_classes = config_.detection.classes;

    auto cam_it = config_.cameras.find(camera_id);
    if (cam_it != config_.cameras.end()) {
        if (cam_it->second.confidence_threshold > 0) {
            conf_threshold = static_cast<float>(cam_it->second.confidence_threshold);
        }
        if (!cam_it->second.classes.empty()) {
            filter_classes = cam_it->second.classes;
        }
    }

    // Helper: deep-copy a frame (avoids pinning pool frames)
    auto copyFrame = [](const FrameData& src) {
        auto copy = std::make_unique<FrameData>();
        copy->pixels = src.pixels;
        copy->width = src.width;
        copy->height = src.height;
        copy->stride = src.stride;
        copy->timestamp = src.timestamp;
        copy->frame_number = src.frame_number;
        return copy;
    };

    // Compute base_url early (needed for snapshot URLs in early notifications)
    std::string base_url = "http://" + config_.api.host + ":" + std::to_string(config_.api.port);
    if (config_.api.host == "0.0.0.0") {
        base_url = "http://192.168.2.5:" + std::to_string(config_.api.port);
    }

    // 7. Live phase: pull frames, write to recorder, sample detections
    auto start_time = SteadyClock::now();
    int frames_since_detection = 0;
    constexpr int DETECTION_SAMPLE_INTERVAL = 3;  // detect every 3rd frame
    int inference_count = 0;

    spdlog::info("EventManager: [{}] live phase started ({:.0f}ms after motion start)",
                 camera_id,
                 std::chrono::duration<double, std::milli>(SteadyClock::now() - start_time).count());

    while (!my_event->stop_requested && !recorder.isMaxDurationReached()) {
        auto frame = buffer->getLatestFrame();
        if (!frame || frame->width != width) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            continue;
        }

        recorder.writeFrame(*frame);
        frames_since_detection++;

        // Sample detection — skip once notification sent (no need to keep inferring)
        if (!early_notification_sent && engine && engine->isLoaded()
            && frames_since_detection >= DETECTION_SAMPLE_INTERVAL) {
            frames_since_detection = 0;
            auto t_inf = SteadyClock::now();
            auto dets = engine->detect(*frame, conf_threshold, iou_threshold, filter_classes);
            auto inf_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t_inf).count();
            inference_count++;

            if (inference_count <= 3 || !dets.empty()) {
                spdlog::info("EventManager: [{}] YOLO inference #{}: {:.0f}ms, {} detections",
                             camera_id, inference_count, inf_ms, dets.size());
            }

            for (const auto& d : dets) {
                all_detections.push_back(d);
                if (d.confidence > best_confidence) {
                    best_confidence = d.confidence;
                    best_frame = copyFrame(*frame);
                    best_detections = dets;
                }
            }

            // Early notification: save snapshot + publish result + launch LLaVA
            // Only fires when best confidence so far meets the notification gate.
            // Keeps re-checking on each detection frame until gate is met.
            if (!dets.empty() && mqtt_) {
                float det_conf = best_detections.front().confidence;
                auto cam_conf_it2 = config_.cameras.find(camera_id);
                double conf_gate = (cam_conf_it2 != config_.cameras.end())
                    ? cam_conf_it2->second.immediate_notification_confidence : 0.70;

                if (det_conf >= conf_gate) {
                    auto first_det_ms = std::chrono::duration<double, std::milli>(
                        SteadyClock::now() - start_time).count();

                    // Save snapshot from best-confidence frame
                    std::string snapshots_dir_early = config_.timeline.snapshots_dir;
                    early_snapshot_path = SnapshotWriter::save(
                        *best_frame, best_detections, camera_id, snapshots_dir_early);

                    std::string early_snap_filename;
                    if (!early_snapshot_path.empty()) {
                        early_snap_filename = std::filesystem::path(early_snapshot_path).filename().string();
                        spdlog::info("EventManager: [{}] snapshot saved at {:.0f}ms: {}",
                                     camera_id, first_det_ms, early_snap_filename);
                    }

                    json early_dets = json::array();
                    for (const auto& d : dets) {
                        early_dets.push_back({
                            {"class", d.class_name},
                            {"confidence", std::round(d.confidence * 1000) / 1000},
                        });
                    }

                    json early_msg = {
                        {"camera_id", camera_id},
                        {"timestamp", hms::time_utils::now_iso8601()},
                        {"detections", early_dets},
                        {"detection_count", static_cast<int>(dets.size())},
                        {"detected_objects", dets[0].class_name},
                        {"snapshot_url", early_snap_filename.empty() ? json(nullptr)
                            : json(base_url + "/snapshots/" + early_snap_filename)},
                    };
                    mqtt_->publish(prefix + "/" + camera_id + "/result", early_msg.dump());

                    spdlog::info("EventManager: [{}] EARLY notification at {:.0f}ms "
                                 "({} @ {:.1f}%)",
                                 camera_id, first_det_ms,
                                 best_detections.front().class_name, det_conf * 100);

                    early_notification_sent = true;

                    // Unload YOLO from GPU — detection is done, free GPU for LLaVA
                    if (engine) {
                        engine->unload();
                    }

                    // Launch LLaVA in parallel with recording (non-blocking)
                    if (config_.llava.enabled && !early_snapshot_path.empty()) {
                        std::vector<std::string> early_classes;
                        for (const auto& d : dets) {
                            early_classes.push_back(d.class_name);
                        }
                        std::string primary_class = VisionClient::selectPrimaryClass(early_classes);
                        auto llava_config = config_.llava;
                        auto snap_path = early_snapshot_path;

                        llava_thread = std::thread([&llava_context, &llava_valid,
                                                    llava_config, snap_path, camera_id, primary_class]() {
                            try {
                                VisionClient vision(llava_config);
                                auto vr = vision.analyze(snap_path, camera_id, primary_class);
                                llava_context = vr.context;
                                llava_valid = vr.is_valid;
                            } catch (const std::exception& e) {
                                spdlog::error("EventManager: LLaVA thread failed for {}: {}", camera_id, e.what());
                            }
                        });

                        spdlog::info("EventManager: [{}] LLaVA launched in parallel at {:.0f}ms",
                                     camera_id, first_det_ms);
                    }
                }
            }
        }

        // Release pool ref before sleeping
        frame.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(1000 / fps));
    }

    // 8. Post-roll: continue recording for post_roll_seconds
    auto postroll_start = SteadyClock::now();
    spdlog::info("EventManager: [{}] post-roll started ({}s), {} inferences so far, {} detections",
                 camera_id, post_roll_seconds, inference_count, all_detections.size());

    recorder.requestStop(post_roll_seconds);
    while (!my_event->stop_requested && !recorder.isPostRollComplete() && !recorder.isMaxDurationReached()) {
        auto frame = buffer->getLatestFrame();
        if (frame && frame->width == width) {
            recorder.writeFrame(*frame);

            // Continue detection sampling during post-roll (skip if already notified)
            frames_since_detection++;
            if (!early_notification_sent && engine && engine->isLoaded()
                && frames_since_detection >= DETECTION_SAMPLE_INTERVAL) {
                frames_since_detection = 0;
                auto t_inf = SteadyClock::now();
                auto dets = engine->detect(*frame, conf_threshold, iou_threshold, filter_classes);
                auto inf_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t_inf).count();
                inference_count++;

                for (const auto& d : dets) {
                    all_detections.push_back(d);
                    if (d.confidence > best_confidence) {
                        best_confidence = d.confidence;
                        best_frame = copyFrame(*frame);
                        best_detections = dets;
                    }
                }

                // Send notification if best detection during post-roll meets gate
                if (!dets.empty() && !early_notification_sent && mqtt_) {
                    float det_conf = best_detections.front().confidence;
                    auto cam_conf_it2 = config_.cameras.find(camera_id);
                    double conf_gate = (cam_conf_it2 != config_.cameras.end())
                        ? cam_conf_it2->second.immediate_notification_confidence : 0.70;

                    if (det_conf >= conf_gate) {
                        auto first_det_ms = std::chrono::duration<double, std::milli>(
                            SteadyClock::now() - start_time).count();

                        // Save snapshot from best-confidence frame
                        std::string snapshots_dir_early = config_.timeline.snapshots_dir;
                        early_snapshot_path = SnapshotWriter::save(
                            *best_frame, best_detections, camera_id, snapshots_dir_early);

                        std::string early_snap_filename;
                        if (!early_snapshot_path.empty()) {
                            early_snap_filename = std::filesystem::path(early_snapshot_path).filename().string();
                            spdlog::info("EventManager: [{}] snapshot saved (post-roll) at {:.0f}ms: {}",
                                         camera_id, first_det_ms, early_snap_filename);
                        }

                        json early_dets = json::array();
                        for (const auto& d : dets) {
                            early_dets.push_back({
                                {"class", d.class_name},
                                {"confidence", std::round(d.confidence * 1000) / 1000},
                            });
                        }

                        json early_msg = {
                            {"camera_id", camera_id},
                            {"timestamp", hms::time_utils::now_iso8601()},
                            {"detections", early_dets},
                            {"detection_count", static_cast<int>(dets.size())},
                            {"detected_objects", dets[0].class_name},
                            {"snapshot_url", early_snap_filename.empty() ? json(nullptr)
                                : json(base_url + "/snapshots/" + early_snap_filename)},
                        };
                        mqtt_->publish(prefix + "/" + camera_id + "/result", early_msg.dump());

                        spdlog::info("EventManager: [{}] EARLY notification (post-roll) at {:.0f}ms "
                                     "({} @ {:.1f}%)",
                                     camera_id, first_det_ms,
                                     best_detections.front().class_name, det_conf * 100);

                        early_notification_sent = true;

                        // Unload YOLO from GPU — detection is done, free GPU for LLaVA
                        if (engine) {
                            engine->unload();
                        }

                        // Launch LLaVA in parallel
                        if (!early_snapshot_path.empty() && config_.llava.enabled) {
                            std::vector<std::string> early_classes;
                            for (const auto& d : dets) {
                                early_classes.push_back(d.class_name);
                            }
                            std::string primary_class = VisionClient::selectPrimaryClass(early_classes);
                            auto llava_config = config_.llava;
                            auto snap_path = early_snapshot_path;

                            llava_thread = std::thread([&llava_context, &llava_valid,
                                                        llava_config, snap_path, camera_id, primary_class]() {
                                try {
                                    VisionClient vision(llava_config);
                                    auto vr = vision.analyze(snap_path, camera_id, primary_class);
                                    llava_context = vr.context;
                                    llava_valid = vr.is_valid;
                                } catch (const std::exception& e) {
                                    spdlog::error("EventManager: LLaVA thread failed for {}: {}", camera_id, e.what());
                                }
                            });

                            spdlog::info("EventManager: [{}] LLaVA launched (post-roll) at {:.0f}ms",
                                         camera_id, first_det_ms);
                        }
                    }
                }
            }
        }
        frame.reset();  // release pool ref before sleeping
        std::this_thread::sleep_for(std::chrono::milliseconds(1000 / fps));
    }

    auto postroll_ms = std::chrono::duration<double, std::milli>(
        SteadyClock::now() - postroll_start).count();
    spdlog::info("EventManager: [{}] post-roll complete ({:.0f}ms)", camera_id, postroll_ms);

    // 9. Finalize recording
    auto t_finalize = SteadyClock::now();
    recorder.finalize();
    spdlog::info("EventManager: [{}] recording finalized ({:.0f}ms)",
                 camera_id,
                 std::chrono::duration<double, std::milli>(SteadyClock::now() - t_finalize).count());

    // Nothing detected — delete recording, log to DB, skip snapshot/LLaVA
    if (all_detections.empty()) {
        // Unload YOLO — no detections, no LLaVA needed
        if (engine) {
            engine->unload();
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            SteadyClock::now() - start_time);
        double duration_seconds = elapsed.count() / 1000.0;

        // Remove the recording file — no detections means no value
        if (!recorder.fileName().empty()) {
            std::string rec_path = events_dir + "/" + recorder.fileName();
            std::error_code ec;
            if (std::filesystem::remove(rec_path, ec)) {
                spdlog::info("EventManager: [{}] removed empty recording {}", camera_id, recorder.fileName());
            }
        }

        // Log 0-detection event to DB for analytics
        try {
            if (db_) {
                hms::EventLogger::create_event(*db_, event_id, camera_id, "", "");
                hms::EventLogger::complete_event(*db_, event_id, duration_seconds,
                                                  recorder.framesWritten(), 0);
            }
        } catch (const std::exception& e) {
            spdlog::error("EventManager: DB logging failed for {}: {}", camera_id, e.what());
        }

        // Signal GPU coordinator — event done, periodic can resume
        if (gpu_coord_) {
            gpu_coord_->eventFinished();
        }

        spdlog::info("EventManager: event {} completed for {} ({:.1f}s, {} frames, 0 detections)",
                     event_id, camera_id, duration_seconds, recorder.framesWritten());
        return;
    }

    // 10. Save snapshot (best detection frame)
    //     If early snapshot was already saved, update only if we got a better detection
    std::string snapshot_path = early_snapshot_path;  // use early snapshot by default
    std::string snapshots_dir = config_.timeline.snapshots_dir;
    if (best_frame && !best_detections.empty() && early_snapshot_path.empty()) {
        // No early snapshot was saved (edge case), save now
        snapshot_path = SnapshotWriter::save(*best_frame, best_detections,
                                             camera_id, snapshots_dir);
    }

    // 11. Compute duration
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        SteadyClock::now() - start_time);
    double duration_seconds = elapsed.count() / 1000.0;

    // 12. Deduplicate detections for MQTT payload (one per class, highest confidence)
    std::unordered_map<std::string, Detection> unique_dets;
    for (const auto& d : all_detections) {
        auto it2 = unique_dets.find(d.class_name);
        if (it2 == unique_dets.end() || d.confidence > it2->second.confidence) {
            unique_dets[d.class_name] = d;
        }
    }

    // Build class counts
    std::unordered_map<std::string, int> class_counts;
    for (const auto& d : all_detections) {
        class_counts[d.class_name]++;
    }

    std::vector<std::string> unique_classes;
    for (const auto& [cls, _] : class_counts) {
        unique_classes.push_back(cls);
    }

    // Build detection message
    std::string detection_message;
    if (unique_classes.empty()) {
        detection_message = "No objects detected";
    } else {
        std::vector<std::string> items;
        for (size_t i = 0; i < std::min(unique_classes.size(), size_t(5)); ++i) {
            const auto& cls = unique_classes[i];
            std::string article = (cls[0] == 'a' || cls[0] == 'e' || cls[0] == 'i'
                                   || cls[0] == 'o' || cls[0] == 'u') ? "an" : "a";
            items.push_back(article + " " + cls);
        }
        detection_message = "Detected ";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i > 0 && i == items.size() - 1) detection_message += " and ";
            else if (i > 0) detection_message += ", ";
            detection_message += items[i];
        }
    }

    // Build deduplicated detection array for MQTT
    json dets_json = json::array();
    for (const auto& [cls, d] : unique_dets) {
        dets_json.push_back({
            {"class", d.class_name},
            {"class_id", d.class_id},
            {"confidence", std::round(d.confidence * 1000) / 1000},
            {"bbox", {{"x1", static_cast<int>(d.x1)},
                      {"y1", static_cast<int>(d.y1)},
                      {"x2", static_cast<int>(d.x2)},
                      {"y2", static_cast<int>(d.y2)}}},
        });
    }

    // Snapshot filename (just the filename for URLs)
    std::string snapshot_filename;
    if (!snapshot_path.empty()) {
        snapshot_filename = std::filesystem::path(snapshot_path).filename().string();
    }

    // Check if best detection is below notification gate — if so, delete recording
    // (keep snapshot + DB, but no point storing video for low-confidence detections)
    bool below_gate = false;
    {
        float best_conf = best_detections.empty() ? 0.0f : best_detections.front().confidence;
        auto cam_conf_it = config_.cameras.find(camera_id);
        double conf_gate = (cam_conf_it != config_.cameras.end())
            ? cam_conf_it->second.immediate_notification_confidence : 0.70;
        below_gate = (best_conf < conf_gate);
        if (below_gate && !recorder.fileName().empty()) {
            std::string rec_path = events_dir + "/" + recorder.fileName();
            std::error_code ec;
            if (std::filesystem::remove(rec_path, ec)) {
                spdlog::info("EventManager: [{}] removed low-confidence recording {} "
                             "(best {:.1f}% < gate {:.0f}%)",
                             camera_id, recorder.fileName(),
                             best_conf * 100, conf_gate * 100);
            }
        }
    }

    // 13. Log to database (non-blocking — catch exceptions to prevent hang)
    try {
        if (db_) {
            std::string db_recording = below_gate ? "" : recorder.fileName();
            hms::EventLogger::create_event(*db_, event_id, camera_id,
                                            db_recording, snapshot_filename);

            std::vector<hms::EventLogger::DetectionRecord> det_records;
            for (const auto& [cls, d] : unique_dets) {
                det_records.push_back({d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2});
            }
            hms::EventLogger::log_detections(*db_, event_id, det_records);

            hms::EventLogger::complete_event(*db_, event_id, duration_seconds,
                                              recorder.framesWritten(),
                                              static_cast<int>(all_detections.size()));
        }
    } catch (const std::exception& e) {
        spdlog::error("EventManager: DB logging failed for {}: {}", camera_id, e.what());
    }

    // 16. LLaVA vision context — join parallel thread if it was launched
    try {
        if (llava_thread.joinable()) {
            spdlog::info("EventManager: [{}] waiting for LLaVA thread...", camera_id);
            llava_thread.join();

            if (llava_valid && mqtt_) {
                json context_msg = {
                    {"camera_id", camera_id},
                    {"timestamp", hms::time_utils::now_iso8601()},
                    {"context", llava_context},
                    {"recording_url", recorder.fileName().empty() ? json(nullptr)
                        : json(base_url + "/events/" + recorder.fileName())},
                    {"recording_filename", recorder.fileName()},
                    {"snapshot_url", snapshot_filename.empty() ? json(nullptr)
                        : json(base_url + "/snapshots/" + snapshot_filename)},
                    {"source", "llava"}
                };
                mqtt_->publish(prefix + "/" + camera_id + "/context",
                               context_msg.dump());
                spdlog::info("EventManager: published LLaVA context for {}: {}",
                             camera_id, llava_context);
            }

            if (db_ && llava_valid) {
                try {
                    hms::EventLogger::log_ai_context(*db_, event_id, camera_id, {
                        .context_text = llava_context,
                        .detected_classes = unique_classes,
                        .source_model = config_.llava.model,
                        .prompt_used = "",  // not available from parallel thread
                        .response_time_seconds = 0,  // tracked in VisionClient log
                        .is_valid = llava_valid,
                    });
                } catch (const std::exception& e) {
                    spdlog::error("EventManager: LLaVA DB log failed for {}: {}", camera_id, e.what());
                }
            }
        } else if (config_.llava.enabled && !snapshot_path.empty() && !best_detections.empty()
                   && !early_notification_sent) {
            // Fallback: LLaVA wasn't launched early (no detection during live phase)
            // Run synchronously now
            float best_conf = best_detections.front().confidence;
            auto cam_conf_it = config_.cameras.find(camera_id);
            double conf_gate = (cam_conf_it != config_.cameras.end())
                ? cam_conf_it->second.immediate_notification_confidence : 0.70;

            if (best_conf >= conf_gate) {
                std::string primary_class = VisionClient::selectPrimaryClass(unique_classes);

                VisionClient vision(config_.llava);
                auto vr = vision.analyze(snapshot_path, camera_id, primary_class);

                if (vr.is_valid && mqtt_) {
                    json context_msg = {
                        {"camera_id", camera_id},
                        {"timestamp", hms::time_utils::now_iso8601()},
                        {"context", vr.context},
                        {"recording_url", recorder.fileName().empty() ? json(nullptr)
                            : json(base_url + "/events/" + recorder.fileName())},
                        {"recording_filename", recorder.fileName()},
                        {"snapshot_url", snapshot_filename.empty() ? json(nullptr)
                            : json(base_url + "/snapshots/" + snapshot_filename)},
                        {"source", "llava"}
                    };
                    mqtt_->publish(prefix + "/" + camera_id + "/context",
                                   context_msg.dump());
                    spdlog::info("EventManager: published LLaVA context for {}: {}",
                                 camera_id, vr.context);
                }

                if (db_) {
                    try {
                        hms::EventLogger::log_ai_context(*db_, event_id, camera_id, {
                            .context_text = vr.context,
                            .detected_classes = unique_classes,
                            .source_model = config_.llava.model,
                            .prompt_used = vision.lastPrompt(),
                            .response_time_seconds = vr.response_time_seconds,
                            .is_valid = vr.is_valid,
                        });
                    } catch (const std::exception& e) {
                        spdlog::error("EventManager: LLaVA DB log failed for {}: {}", camera_id, e.what());
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        spdlog::error("EventManager: LLaVA failed for {}: {}", camera_id, e.what());
    }

    // 17. Signal GPU coordinator — event processing fully done, periodic can resume
    if (gpu_coord_) {
        gpu_coord_->eventFinished();
        spdlog::debug("EventManager: [{}] GPU coordinator signaled — event finished", camera_id);
    }

    spdlog::info("EventManager: event {} completed for {} ({:.1f}s, {} frames, {} detections)",
                 event_id, camera_id, duration_seconds,
                 recorder.framesWritten(), all_detections.size());
}

std::string EventManager::generateEventId() {
    // Simple UUID-like ID: timestamp + random suffix
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count();

    static std::mt19937 gen(std::random_device{}());
    std::uniform_int_distribution<uint32_t> dist;
    uint32_t r = dist(gen);

    char buf[32];
    snprintf(buf, sizeof(buf), "%lx-%08x",
             static_cast<unsigned long>(ms), r);
    return buf;
}

}  // namespace hms
