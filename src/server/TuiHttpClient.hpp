#pragma once

#include "server/TuiDashboard.hpp"

#include <json/json.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace aila::server::tui {

inline constexpr size_t kMaxTuiHttpBodyBytes = 16u * 1024u * 1024u;

struct TuiHttpEndpoint {
    std::string url;
    std::string host;
    uint16_t port = 8080;
    std::string basePath;
    std::string apiKey;
};

struct TuiHttpResponse {
    int status = 0;
    std::string body;
    std::string error;
};

std::string NormalizeConnectHost(std::string_view host);
TuiHttpEndpoint MakeServerAttachEndpoint(std::string_view host, uint16_t port, std::string_view apiKey = {});
bool ParseHttpBaseUrl(std::string_view url, TuiHttpEndpoint& out, std::string* errorOut = nullptr);

TuiHttpResponse TuiHttpRequest(const TuiHttpEndpoint& endpoint,
                               std::string_view method,
                               std::string_view pathAndQuery,
                               std::string_view jsonBody = {},
                               int timeoutMs = 1500);

class TuiServerPoller {
public:
    explicit TuiServerPoller(TuiHttpEndpoint endpoint);

    const TuiHttpEndpoint& Endpoint() const noexcept { return endpoint_; }
    void ResetSession() noexcept;

    bool Poll(TuiSnapshot& snap, bool forceConfig = false, int timeoutMs = 1500);
    bool PostConfigPatch(const Json::Value& patch, TuiSnapshot& snap, std::string& noticeOut, int timeoutMs = 2000);
    bool PostRestart(std::string& noticeOut, int timeoutMs = 2000);
    bool PostRuntimeYield(int level,
                          std::string_view reason,
                          bool autoResume,
                          std::string& noticeOut,
                          int timeoutMs = 30000);
    bool PostRuntimeResume(std::string_view leaseId, std::string& noticeOut, int timeoutMs = 60000);
    bool PostCacheFlush(std::string& noticeOut, int timeoutMs = 15000);
    bool PostCachePin(uint64_t entryId, bool pinned, std::string& noticeOut, int timeoutMs = 5000);
    bool PostCacheEvict(uint64_t entryId, bool includePinned, std::string& noticeOut, int timeoutMs = 5000);

private:
    TuiHttpEndpoint endpoint_;
    uint64_t latestSeq_ = 0;
    uint64_t pollCounter_ = 0;
    int64_t lastUptimeS_ = -1;
    bool hasLogsBaseline_ = false;
    bool hasConfig_ = false;
    bool detectedDFlash2_ = false;
};

} // namespace aila::server::tui
