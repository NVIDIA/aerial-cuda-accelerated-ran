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

#include "timeline_ipc.hpp"

#include "nv_ipc.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace cubb::timeline
{
namespace
{

constexpr uint32_t kMagic       = 0x4342544CU; // "CBTL"
constexpr int32_t  kSetupMsgId  = 0xE0;
constexpr int32_t  kStateMsgId  = 0xE1;
constexpr int32_t  kOriginMsgId = 0xE2;

struct SetupWire
{
    uint32_t                                magic;
    uint32_t                                version;
    uint32_t                                slot_count;
    uint32_t                                slot_duration_us;
    std::array<CUipcEventHandle, kMaxSlotEvents> slot_events;
};

struct StateWire
{
    uint32_t magic;
    uint32_t version;
    uint32_t state;
    uint32_t reserved;
    uint64_t frame_id;
};

struct OriginWire final
{
    uint32_t magic{};
    uint32_t version{};
    Origin origin;
};

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error("timeline IPC: " + message);
}

} // namespace

struct Channel::Impl
{
    Role                      role;
    std::chrono::milliseconds timeout;
    nv_ipc_t*                 ipc = nullptr;

    Impl(Role channel_role, std::chrono::milliseconds channel_timeout)
        : role(channel_role), timeout(channel_timeout) {}

    ~Impl()
    {
        if(ipc != nullptr)
        {
            ipc->ipc_destroy(ipc);
        }
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    void send(int32_t message_id, const void* payload, size_t payload_size)
    {
        nv_ipc_msg_t message{};
        message.msg_id    = message_id;
        message.msg_len   = static_cast<int32_t>(payload_size);
        message.data_len  = 0;
        message.data_pool = NV_IPC_MEMPOOL_CPU_MSG;

        if(ipc->tx_allocate(ipc, &message, 0) != 0)
        {
            fail("could not allocate a transmit message");
        }
        if(message.msg_buf == nullptr)
        {
            ipc->tx_release(ipc, &message);
            fail("transmit allocation returned no message buffer");
        }
        std::memcpy(message.msg_buf, payload, payload_size);
        if(ipc->tx_send_msg(ipc, &message) != 0)
        {
            ipc->tx_release(ipc, &message);
            fail("could not send a message");
        }
        // receive() polls the shared ring; no peer waits on an eventfd. Posting
        // one here would race nvIPC's asynchronous eventfd connection at startup.
    }

    template<typename Wire>
    [[nodiscard]] Wire receive(int32_t expected_message_id)
    {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while(std::chrono::steady_clock::now() < deadline)
        {
            nv_ipc_msg_t message{};
            if(ipc->rx_recv_msg(ipc, &message) >= 0)
            {
                Wire wire{};
                const bool valid = message.msg_id == expected_message_id &&
                                   message.msg_len == static_cast<int32_t>(sizeof(Wire)) &&
                                   message.msg_buf != nullptr;
                if(valid)
                {
                    std::memcpy(&wire, message.msg_buf, sizeof(Wire));
                }
                const int release_status = ipc->rx_release(ipc, &message);
                if(release_status < 0)
                {
                    fail("could not release a received message");
                }
                if(!valid)
                {
                    fail("received an unexpected or malformed message");
                }
                return wire;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        fail("timed out waiting for peer");
    }
};

Role role_from_environment()
{
    const char* value = std::getenv("CUBB_TIMELINE_ROLE");
    if(value == nullptr || std::string_view(value).empty())
    {
        return Role::disabled;
    }
    if(std::string_view(value) == "publisher")
    {
        return Role::publisher;
    }
    if(std::string_view(value) == "subscriber")
    {
        return Role::subscriber;
    }
    fail("CUBB_TIMELINE_ROLE must be 'publisher' or 'subscriber'");
}

const char* role_name(Role role)
{
    switch(role)
    {
    case Role::disabled: return "disabled";
    case Role::publisher: return "publisher";
    case Role::subscriber: return "subscriber";
    }
    return "unknown";
}

Channel::Channel(Role role, std::string config_path, std::chrono::milliseconds timeout)
    : impl_(std::make_unique<Impl>(role, timeout))
{
    if(role != Role::publisher && role != Role::subscriber)
    {
        fail("channel role must be publisher or subscriber");
    }
    if(timeout.count() <= 0)
    {
        fail("timeout must be positive");
    }

    nv_ipc_config_t config{};
    const nv_ipc_module_t module =
        role == Role::publisher ? NV_IPC_MODULE_PRIMARY : NV_IPC_MODULE_SECONDARY;
    if(load_nv_ipc_yaml_config(&config, config_path.c_str(), module) != 0)
    {
        fail("could not load configuration '" + config_path + "'");
    }

    if(config.ipc_transport != NV_IPC_TRANSPORT_SHM)
    {
        fail("timeline channel requires shared-memory transport");
    }

    const auto validate_shared_config = [&config]() {
        if(config.transport_config.shm.cuda_device_id != -1)
        {
            fail("timeline shared memory must disable CUDA data pools (cuda_device_id: -1)");
        }
        const int capacity = nv_ipc_get_buf_size(&config, NV_IPC_MEMPOOL_CPU_MSG);
        if(capacity < 0 || static_cast<size_t>(capacity) < std::max({sizeof(SetupWire), sizeof(StateWire), sizeof(OriginWire)}))
        {
            fail("CPU message pool is too small for timeline messages");
        }
    };
    if(role == Role::publisher)
    {
        validate_shared_config();
    }

    if(const char* prefix = std::getenv("CUBB_TIMELINE_PREFIX");
       prefix != nullptr && std::string_view(prefix).size() > 0)
    {
        if(std::string_view(prefix).size() >= sizeof(config.transport_config.shm.prefix))
        {
            fail("CUBB_TIMELINE_PREFIX is too long");
        }
        std::strncpy(config.transport_config.shm.prefix,
                     prefix,
                     sizeof(config.transport_config.shm.prefix) - 1);
        config.transport_config.shm.prefix[sizeof(config.transport_config.shm.prefix) - 1] = '\0';
    }

    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do
    {
        impl_->ipc = create_nv_ipc_interface(&config);
        if(impl_->ipc != nullptr)
        {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    } while(role == Role::subscriber && std::chrono::steady_clock::now() < deadline);

    if(impl_->ipc == nullptr)
    {
        fail("could not create the nvIPC interface");
    }

    // Secondary creation imports the primary's pool sizes into config.
    validate_shared_config();

    if(role == Role::publisher)
    {
        if(const char* value = std::getenv("CUBB_TIMELINE_PUBLISHER_READY_DELAY_MS");
           value != nullptr && std::string_view(value).size() > 0)
        {
            const std::string_view text(value);
            uint32_t delay_ms{};
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), delay_ms);
            if(parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
            {
                fail("publisher ready delay must be an unsigned millisecond count");
            }
            const auto delay = std::chrono::milliseconds(delay_ms);
            if(delay > timeout)
            {
                fail("publisher ready delay exceeds the timeline timeout");
            }
            std::this_thread::sleep_for(delay);
        }
    }
}

Channel::~Channel() = default;

void Channel::send_setup(const Setup& setup)
{
    if(impl_->role != Role::publisher)
    {
        fail("only the publisher can send setup");
    }
    if(setup.slot_duration_us == 0 || setup.slot_events.empty() || setup.slot_events.size() > kMaxSlotEvents)
    {
        fail("invalid slot event count or duration");
    }
    SetupWire wire{};
    wire.magic            = kMagic;
    wire.version          = kProtocolVersion;
    wire.slot_count       = static_cast<uint32_t>(setup.slot_events.size());
    wire.slot_duration_us = setup.slot_duration_us;
    std::copy(setup.slot_events.begin(), setup.slot_events.end(), wire.slot_events.begin());
    impl_->send(kSetupMsgId, &wire, sizeof(wire));
}

Setup Channel::receive_setup()
{
    if(impl_->role != Role::subscriber)
    {
        fail("only the subscriber can receive setup");
    }
    const SetupWire wire = impl_->receive<SetupWire>(kSetupMsgId);
    if(wire.magic != kMagic || wire.version != kProtocolVersion ||
       wire.slot_count == 0 || wire.slot_count > kMaxSlotEvents || wire.slot_duration_us == 0)
    {
        fail("received an incompatible setup message");
    }
    Setup setup{};
    setup.slot_duration_us = wire.slot_duration_us;
    setup.slot_events.assign(wire.slot_events.begin(), wire.slot_events.begin() + wire.slot_count);
    return setup;
}

void Channel::send_state(State state, uint64_t frame_id)
{
    const StateWire wire{kMagic, kProtocolVersion, static_cast<uint32_t>(state), 0, frame_id};
    impl_->send(kStateMsgId, &wire, sizeof(wire));
}

void Channel::send_abort(uint64_t frame_id) noexcept
{
    try
    {
        send_state(State::abort, frame_id);
    }
    catch(...)
    {
        // The peer falls back to its own timeout.
    }
}

void Channel::send_origin(Origin origin)
{
    if(impl_->role != Role::publisher || origin.gpu_ns == 0)
    {
        fail("only the publisher can send a nonzero GPU origin");
    }
    const OriginWire wire{.magic = kMagic, .version = kProtocolVersion, .origin = origin};
    impl_->send(kOriginMsgId, &wire, sizeof(wire));
}

uint64_t Channel::receive_origin(uint64_t frame_id)
{
    if(impl_->role != Role::subscriber)
    {
        fail("only the subscriber can receive a GPU origin");
    }
    const auto wire = impl_->receive<OriginWire>(kOriginMsgId);
    if(wire.magic != kMagic || wire.version != kProtocolVersion ||
       wire.origin.frame_id != frame_id || wire.origin.gpu_ns == 0)
    {
        fail("received an incompatible GPU origin");
    }
    return wire.origin.gpu_ns;
}

void Channel::wait_state(State state, uint64_t frame_id)
{
    const StateWire wire = impl_->receive<StateWire>(kStateMsgId);
    if(wire.magic != kMagic || wire.version != kProtocolVersion)
    {
        fail("received an incompatible state message");
    }
    if(wire.state == static_cast<uint32_t>(State::abort))
    {
        fail("peer aborted frame " + std::to_string(wire.frame_id));
    }
    if(wire.state != static_cast<uint32_t>(state) || wire.frame_id != frame_id)
    {
        fail("state sequence mismatch");
    }
}

} // namespace cubb::timeline
