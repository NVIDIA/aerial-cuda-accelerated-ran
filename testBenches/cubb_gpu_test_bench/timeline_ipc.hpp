/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#if !defined(CUBB_TIMELINE_IPC_HPP_INCLUDED_)
#define CUBB_TIMELINE_IPC_HPP_INCLUDED_

#include <cuda.h>

#include <chrono>
#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct nv_ipc_t;

namespace cubb::timeline
{

inline constexpr uint32_t kProtocolVersion = 2;
inline constexpr uint32_t kMaxSlotEvents   = 16;

enum class Role
{
    disabled,
    publisher,
    subscriber
};

enum class State : uint32_t
{
    setup_ready = 1,
    phy_armed   = 2,
    mac_armed   = 3,
    mac_done    = 4,
    abort       = 5,
    shutdown_ready = 6,
    shutdown_ack   = 7,
    shutdown_done  = 8
};

struct Setup
{
    uint32_t                      slot_duration_us = 500;
    std::vector<CUipcEventHandle> slot_events;
};

struct Origin final
{
    uint64_t frame_id{};
    uint64_t gpu_ns{};
};

/** Compute the shift from a local timing origin to the publisher's origin.
 * @param[in] local_ns GPU timestamp sampled beside the local CUDA timing event.
 * @param[in] publisher_ns Physical slot-zero timestamp from the same GPU clock.
 * @return Signed correction in milliseconds, added to local event offsets.
 */
[[nodiscard]] inline float origin_correction_ms(uint64_t local_ns, uint64_t publisher_ns) noexcept
{
    // Subtract before converting: absolute GPU timestamps can exceed double precision.
    const double difference_ns = local_ns >= publisher_ns
        ? static_cast<double>(local_ns - publisher_ns)
        : -static_cast<double>(publisher_ns - local_ns);
    return std::chrono::duration<float, std::milli>(
        std::chrono::duration<double, std::nano>(difference_ns)).count();
}

[[nodiscard]] Role role_from_environment();
[[nodiscard]] const char* role_name(Role role);

class Channel final
{
public:
    Channel(Role role, std::string config_path, std::chrono::milliseconds timeout);
    ~Channel();

    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    Channel(Channel&&) = delete;
    Channel& operator=(Channel&&) = delete;

    /**
     * Send the publisher's slot duration and exported CUDA event handles.
     *
     * @param[in] setup Slot duration and exported slot-boundary event handles.
     * @throws std::runtime_error If the message cannot be allocated or sent.
     */
    void send_setup(const Setup& setup);

    /**
     * Receive and validate the publisher's timeline setup as a subscriber.
     *
     * @return Slot duration and exported CUDA event handles for the shared timeline.
     * @throws std::runtime_error On timeout, peer abort, or a malformed setup message.
     */
    [[nodiscard]] Setup receive_setup();

    /**
     * Send a synchronization state tagged with its frame identifier.
     *
     * @param[in] state Synchronization state to publish to the peer.
     * @param[in] frame_id Frame identifier that the peer must match.
     * @throws std::runtime_error If the message cannot be allocated or sent.
     */
    void send_state(State state, uint64_t frame_id);

    /**
     * Wait for and validate the peer's expected state and frame identifier.
     *
     * @param[in] state Synchronization state expected from the peer.
     * @param[in] frame_id Frame identifier expected from the peer.
     * @throws std::runtime_error On timeout, peer abort, or an unexpected state or frame.
     */
    void wait_state(State state, uint64_t frame_id);

    /**
     * Best-effort notification that this peer is abandoning a frame.
     *
     * Transport errors are swallowed so this can run during stack unwinding.
     *
     * @param[in] frame_id Frame identifier being abandoned.
     */
    void send_abort(uint64_t frame_id) noexcept;

    /** Send the completed frame's physical slot-zero timestamp.
     * @param[in] origin Frame identifier and GPU timestamp in nanoseconds.
     * @throws std::runtime_error On invalid timestamp or transport failure.
     */
    void send_origin(Origin origin);

    /** Receive the publisher's timestamp after local GPU completion.
     * @param[in] frame_id Expected frame identifier.
     * @return Publisher's slot-zero timestamp in GPU nanoseconds.
     * @throws std::runtime_error On timeout or malformed/incorrect-frame data.
     */
    [[nodiscard]] uint64_t receive_origin(uint64_t frame_id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * Scope guard for one timeline frame.
 *
 * If the scope is left by an exception, the guard first runs the release
 * callback (for example, opening a GPU launch gate so parked streams can drain
 * before worker teardown synchronizes the device) and then notifies the peer
 * with State::abort. The peer's wait_state() then fails immediately instead of
 * waiting for its timeout. Normal scope exit does nothing.
 */
class FrameAbortGuard final
{
public:
    /**
     * Arm the guard for a frame.
     *
     * @param[in] channel Timeline channel; nullptr disables the guard.
     * @param[in] frame_id Frame identifier reported in the abort message.
     * @param[in] release Callback run before the abort message; may be empty and must not throw.
     */
    FrameAbortGuard(Channel* channel, uint64_t frame_id, std::function<void()> release = {})
        : channel_(channel), frame_id_(frame_id), release_(std::move(release))
    {
    }

    /**
     * Abort the frame if the scope is being left by an exception.
     *
     * Acts only when the channel is non-null and more exceptions are in flight
     * than at construction. It then runs the release callback, swallowing any
     * exception it throws, and sends State::abort for the frame through
     * Channel::send_abort(), which never throws. Normal scope exit does nothing.
     */
    ~FrameAbortGuard()
    {
        if(channel_ == nullptr || std::uncaught_exceptions() <= uncaught_on_entry_)
        {
            return;
        }
        if(release_)
        {
            try
            {
                release_();
            }
            catch(...)
            {
            }
        }
        channel_->send_abort(frame_id_);
    }

    /** Stop guarding after the peer has completed the normal shutdown exchange. */
    void dismiss() noexcept
    {
        channel_ = nullptr;
    }

    FrameAbortGuard(const FrameAbortGuard&) = delete;
    FrameAbortGuard& operator=(const FrameAbortGuard&) = delete;
    FrameAbortGuard(FrameAbortGuard&&) = delete;
    FrameAbortGuard& operator=(FrameAbortGuard&&) = delete;

private:
    Channel*              channel_;
    uint64_t              frame_id_;
    std::function<void()> release_;
    int                   uncaught_on_entry_ = std::uncaught_exceptions();
};

/**
 * Own the role-specific handshake and gate release for one frame.
 *
 * Used on the benchmark coordination thread. The channel must outlive the frame.
 * Power frames omit finish_after_gpu_completion() to retain pipelined submission.
 *
 * @tparam Release Non-throwing callable that opens the GPU gate for a given value.
 */
template<std::invocable<uint32_t> Release>
class FrameSession final
{
public:
    /**
     * @param[in] channel Peer transport; nullptr disables timeline coordination.
     * @param[in] role This process's timeline role.
     * @param[in] frame_id Protocol sequence number.
     * @param[in] release Gate release callback, retained until scope exit.
     */
    FrameSession(Channel* channel, Role role, uint64_t frame_id, Release release)
        : channel_(channel), role_(channel ? role : Role::disabled), frame_id_(frame_id),
          release_(std::move(release)),
          abort_(channel, frame_id, [this] { release_(gate_value()); })
    {
    }

    FrameSession(const FrameSession&) = delete;
    FrameSession& operator=(const FrameSession&) = delete;
    FrameSession(FrameSession&&) = delete;
    FrameSession& operator=(FrameSession&&) = delete;
    ~FrameSession() = default;

    /**
     * Wait for peer readiness before installing the publisher's GPU gate.
     *
     * @param[in] install_gate Callable that sets every publisher worker's wait value.
     * @throws std::runtime_error On a peer or transport failure.
     */
    void begin(std::invocable<uint32_t> auto&& install_gate)
    {
        if(role_ == Role::publisher)
        {
            channel_->wait_state(State::setup_ready, frame_id_);
            std::forward<decltype(install_gate)>(install_gate)(gate_value());
        }
        else if(role_ == Role::subscriber)
        {
            channel_->send_state(State::setup_ready, frame_id_);
            channel_->wait_state(State::phy_armed, frame_id_);
        }
    }

    /** Exchange submission readiness and open the publisher's gate.
     * @throws std::runtime_error On a peer or transport failure.
     */
    void arm()
    {
        if(role_ == Role::publisher)
        {
            channel_->send_state(State::phy_armed, frame_id_);
            channel_->wait_state(State::mac_armed, frame_id_);
            release_(gate_value());
        }
        else if(role_ == Role::subscriber)
        {
            channel_->send_state(State::mac_armed, frame_id_);
        }
    }

    /** Transfer the completed publisher origin before acknowledging the frame.
     * @param[in] local_origin Publisher's evaluated GPU origin; absent on the subscriber.
     * @return The peer origin on subscribers; otherwise no value.
     * @throws std::runtime_error On peer/transport failure.
     * @throws std::invalid_argument If the publisher omits its origin.
     */
    [[nodiscard]] std::optional<uint64_t> exchange_origin(std::optional<uint64_t> local_origin)
    {
        if(role_ == Role::publisher)
        {
            if(!local_origin)
            {
                throw std::invalid_argument("publisher frame requires an evaluated GPU origin");
            }
            channel_->send_origin({.frame_id = frame_id_, .gpu_ns = *local_origin});
        }
        else if(role_ == Role::subscriber)
        {
            return channel_->receive_origin(frame_id_);
        }
        return std::nullopt;
    }

    /** Exchange completion after local GPU synchronization for a measured frame.
     * @throws std::runtime_error On a peer or transport failure.
     */
    void finish_after_gpu_completion()
    {
        if(role_ == Role::subscriber)
        {
            channel_->send_state(State::mac_done, frame_id_);
        }
        else if(role_ == Role::publisher)
        {
            channel_->wait_state(State::mac_done, frame_id_);
        }
    }

private:
    [[nodiscard]] uint32_t gate_value() const noexcept
    {
        // GEQ waits compare cyclic signed differences; UINT32_MAX is no escape value.
        return static_cast<uint32_t>(frame_id_ + 1);
    }

    Channel* channel_{};
    Role role_{Role::disabled};
    uint64_t frame_id_{};
    Release release_;
    FrameAbortGuard abort_;
};

} // namespace cubb::timeline

#endif // CUBB_TIMELINE_IPC_HPP_INCLUDED_
