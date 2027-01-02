#undef NDEBUG
#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"

#include <json/json.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <WinSock2.h>
#include <WS2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cassert>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace aila::server::tui;

std::vector<std::string> SplitLines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        lines.push_back(line);
    }
    return lines;
}

void CheckFrameExactGeometry(const TuiSnapshot& snap, const TuiViewState& state, int cols, int rows) {
    const std::string frame = RenderTuiFrame(snap, state, cols, rows);
    const auto lines = SplitLines(frame);
    if (static_cast<int>(lines.size()) != rows) {
        std::cerr << "Row mismatch for " << cols << "x" << rows << ": got " << lines.size() << "\n";
        assert(static_cast<int>(lines.size()) == rows);
    }
    for (int r = 0; r < rows; ++r) {
        const int w = Utf8DisplayWidth(lines[static_cast<size_t>(r)]);
        if (w != cols) {
            std::cerr << "Col width mismatch at row " << r << " (" << cols << "x" << rows
                      << "): got " << w << ", stripped=[" << StripAnsi(lines[static_cast<size_t>(r)]) << "]\n";
            assert(w == cols);
        }
    }
}

void TestUtf8DisplayWidth() {
    assert(Utf8DisplayWidth("hello") == 5);
    assert(Utf8DisplayWidth("\x1b[38;2;52;211;153m● GEN\x1b[0m") == 5);
    assert(Utf8DisplayWidth("中文ab") == 6);
    assert(Utf8DisplayWidth("╭─╮│") == 4);
    assert(Utf8DisplayWidth("⣿⣶⣤") == 3);
    assert(FitDisplayWidth("abcdef", 4, true) == "abc~");
    assert(FitDisplayWidth("ab", 5, true) == "ab   ");
}

void TestTelemetryJsonParsing() {
    Json::Value root(Json::objectValue);
    root["timestamp_ms"] = Json::Int64(1765280001000LL);
    root["uptime_s"] = Json::Int64(3661);
    root["model"]["id"] = "Qwen4-35B-A3B-BNB-NF4";
    root["model"]["backend"] = "qwen4exp_nf4";
    root["model"]["kv_type"] = "int8";
    root["model"]["context_tokens"] = 8192;
    root["model"]["max_sessions"] = 4;
    root["model"]["host"] = "127.0.0.1";
    root["model"]["port"] = 8080;

    root["state"]["model_state"] = "generating";
    root["state"]["active_requests"] = 1;

    root["speed"]["decode_tok_per_s"] = 125.4;
    root["speed"]["prefill_tok_per_s"] = 1890.0;
    root["speed"]["last_ttft_ms"] = 48.2;
    root["speed"]["total_requests_served"] = 17;

    root["hardware"]["gpu_name"] = "Intel(R) Arc(TM) A770 Graphics";
    root["hardware"]["gpu_load_pct"] = 98.5;
    root["hardware"]["vram_used_bytes"] = Json::UInt64(14000ULL * 1024ULL * 1024ULL);
    root["hardware"]["vram_total_bytes"] = Json::UInt64(16384ULL * 1024ULL * 1024ULL);

    root["engine"]["is_moe"] = true;
    root["engine"]["experts_vram"] = 7224;
    root["engine"]["experts_ram"] = 3016;
    root["engine"]["experts_total"] = 10240;

    Json::Value slot(Json::objectValue);
    slot["slot"] = 1;
    slot["state"] = "generating";
    slot["mode"] = "chat";
    slot["live_tok_per_s"] = 125.4;
    slot["context_used"] = 2048;
    slot["context_capacity"] = 8192;
    root["slots"].append(slot);

    TuiSnapshot snap;
    assert(ParseTelemetryJson(root, snap));
    assert(snap.connected && !snap.isDemo);
    assert(snap.modelId == "Qwen4-35B-A3B-BNB-NF4");
    assert(snap.decodeTokPerS > 125.0);
    assert(snap.isMoe && snap.expertsVram == 7224);
    assert(snap.slots.size() == 1 && snap.slots[0].state == "generating");

    Json::Value dfRoot = root;
    dfRoot["engine"]["mtp_enabled"] = false;
    dfRoot["engine"]["dflash2_enabled"] = true;
    dfRoot["engine"]["dflash2_block_size"] = 8;
    TuiSnapshot dfSnap;
    assert(ParseTelemetryJson(dfRoot, dfSnap));
    assert(!dfSnap.mtpEnabled && dfSnap.speculativeLabel == "DFlash 2 B=8");

    Json::Value logs(Json::objectValue);
    logs["latest_seq"] = 12;
    Json::Value entry(Json::objectValue);
    entry["seq"] = 12;
    entry["timestamp"] = "2026-12-09 19:50:00.123";
    entry["level"] = "warning";
    entry["source"] = "http";
    entry["message"] = "test warning";
    entry["numeric_level"] = 2;
    logs["entries"].append(entry);
    uint64_t latest = 0;
    assert(ParseLogsJson(logs, snap.logs, &latest));
    assert(latest == 12 && snap.logs.size() == 1 && snap.logs[0].numericLevel == 2);
    (void)latest;

    // CSI / control-character sanitization (P1 #1)
    Json::Value dirty = root;
    dirty["model"]["id"] = "\x1b[2J\x1b]0;pwn\x07Qwen\r\n4\x1b[31mX";
    dirty["hardware"]["gpu_name"] = "Arc\x1b[1mA770\tPro\x7f";
    TuiSnapshot cleanSnap;
    assert(ParseTelemetryJson(dirty, cleanSnap));
    for (unsigned char c : cleanSnap.modelId) {
        assert(c >= 0x20 && c != 0x7f && c != 0x1b);
    }
    assert(cleanSnap.modelId.find("[2J") == std::string::npos);
    assert(cleanSnap.modelId.find("Qwen") != std::string::npos);
    for (unsigned char c : cleanSnap.gpuName) {
        assert(c >= 0x20 && c != 0x7f && c != 0x1b);
    }
    Json::Value dirtyLogs(Json::objectValue);
    dirtyLogs["latest_seq"] = 1;
    Json::Value dirtyEntry(Json::objectValue);
    dirtyEntry["seq"] = 1;
    dirtyEntry["timestamp"] = "2026-12-09 19:50:00";
    dirtyEntry["level"] = "info";
    dirtyEntry["source"] = "worker\r\n";
    dirtyEntry["message"] = "\x1b[2Jline1\nline2\x07\x1b[0m";
    dirtyLogs["entries"].append(dirtyEntry);
    std::vector<TuiLogEntry> cleanLogs;
    assert(ParseLogsJson(dirtyLogs, cleanLogs));
    assert(cleanLogs.size() == 1);
    for (unsigned char c : cleanLogs[0].message) {
        assert(c >= 0x20 && c != 0x7f && c != 0x1b);
    }
    assert(cleanLogs[0].message.find("[2J") == std::string::npos);
    assert(cleanLogs[0].message.find("line1") != std::string::npos);
}

void TestGeometryAcrossViewsAndSizes() {
    TuiSnapshot snap = GenerateDemoSnapshot(7, TuiDemoScenario::Generating);
    for (TuiTab tab : {TuiTab::Overview, TuiTab::Requests, TuiTab::Logs, TuiTab::Config}) {
        for (bool plain : {false, true}) {
            for (bool compact : {false, true}) {
                TuiViewState st;
                st.activeTab = tab;
                st.plainMode = plain;
                st.compactBanner = compact;
                st.tick = 7;
                CheckFrameExactGeometry(snap, st, 40, 16);
                CheckFrameExactGeometry(snap, st, 80, 19);
                CheckFrameExactGeometry(snap, st, 80, 24);
                CheckFrameExactGeometry(snap, st, 120, 36);
                CheckFrameExactGeometry(snap, st, 136, 38);
                CheckFrameExactGeometry(snap, st, 140, 40);
                CheckFrameExactGeometry(snap, st, 160, 44);
            }
        }
    }

    // Banner X-brackets must be symmetric (either on both row 1 & row 6, or on neither)
    for (int cols : {120, 140, 160}) {
        TuiViewState st;
        st.plainMode = true;
        const auto lines = SplitLines(RenderTuiFrame(snap, st, cols, 40));
        const bool hasTopBracket = (StripAnsi(lines[1]).find("+-      -+") != std::string::npos);
        const bool hasBotBracket = (StripAnsi(lines[6]).find("+-      -+") != std::string::npos);
        assert(hasTopBracket == hasBotBracket);
        if (cols >= 140) assert(hasTopBracket && hasBotBracket);
    }

    // Disconnected & initializing edge snapshots must also preserve exact geometry
    {
        TuiSnapshot offline;
        offline.connected = false;
        offline.isDemo = false;
        offline.endpointLabel = "127.0.0.1:8080";
        offline.modelState = "error";
        offline.errorMessage = "Waiting for AilaServer...";
        TuiViewState st;
        CheckFrameExactGeometry(offline, st, 136, 38);
        CheckFrameExactGeometry(offline, st, 80, 24);
        st.seamMode = TuiSeamMode::Powerline;
        CheckFrameExactGeometry(offline, st, 136, 38);
        st.seamMode = TuiSeamMode::Triangle;
        CheckFrameExactGeometry(offline, st, 136, 38);
    }
}

void TestKeyHandling() {
    TuiViewState st;
    TuiSnapshot snap = GenerateDemoSnapshot(0, st.demoScenario);
    assert(HandleTuiKey('2', st, &snap) && st.activeTab == TuiTab::Requests);
    assert(HandleTuiKey('j', st, &snap) && st.requestSelectedIndex == 1);
    assert(HandleTuiKey('3', st, &snap) && st.activeTab == TuiTab::Logs);
    assert(HandleTuiKey('4', st, &snap) && st.activeTab == TuiTab::Config);
    assert(HandleTuiKey('j', st, &snap) && st.configSelectedIndex == 1);
    assert(HandleTuiKey('b', st, &snap) && st.compactBanner);
    assert(HandleTuiKey('s', st, &snap) && st.seamMode == TuiSeamMode::Powerline);
    assert(HandleTuiKey('s', st, &snap) && st.seamMode == TuiSeamMode::Triangle);
    assert(HandleTuiKey('s', st, &snap) && st.seamMode == TuiSeamMode::Block);
    assert(HandleTuiKey(' ', st, &snap) && st.paused);
    assert(HandleTuiKey('d', st, &snap) && st.demoScenario == TuiDemoScenario::Prefilling);
    st.confirmRestartPending = true;
    assert(HandleTuiKey('p', st, &snap) && !st.confirmRestartPending);
    st.confirmRestartPending = true;
    assert(HandleTuiKey('b', st, &snap) && !st.confirmRestartPending);
    st.confirmRestartPending = true;
    assert(HandleTuiKey(' ', st, &snap) && !st.confirmRestartPending);
    assert(HandleTuiKey('2', st, &snap) && st.activeTab == TuiTab::Requests);
    assert(HandleTuiKey('j', st, &snap));
    assert(HandleTuiKey('k', st, &snap) && st.requestSelectedIndex == 1);
    assert(HandleTuiKey('k', st, &snap) && st.requestSelectedIndex == 0);
    assert(!HandleTuiKey('q', st, &snap));
}

void TestUrlParsingAndAttachHelpers() {
    assert(NormalizeConnectHost("0.0.0.0") == "127.0.0.1");
    assert(NormalizeConnectHost("::") == "::1");
    assert(NormalizeConnectHost("[::1]") == "::1");

    TuiHttpEndpoint ep;
    assert(ParseHttpBaseUrl("http://127.0.0.1:8081", ep));
    assert(ep.host == "127.0.0.1" && ep.port == 8081 && ep.url == "http://127.0.0.1:8081");

    assert(ParseHttpBaseUrl("127.0.0.1:9090/", ep));
    assert(ep.host == "127.0.0.1" && ep.port == 9090);

    assert(ParseHttpBaseUrl("http://[::1]:8082", ep));
    assert(ep.host == "::1" && ep.port == 8082);

    std::string err;
    assert(!ParseHttpBaseUrl("https://127.0.0.1:8080", ep, &err) && !err.empty());

    assert(!ParseHttpBaseUrl("http://127.0.0.1:8080\r\nX: 1", ep, &err));
    assert(ParseHttpBaseUrl("http://127.0.0.1:8080/prefix", ep, &err) && ep.basePath == "/prefix");
    assert(!ParseHttpBaseUrl("http://127.0.0.1:8080/bad path", ep, &err));
    assert(!ParseHttpBaseUrl("http://127.0.0.1:8080?a=1", ep, &err));
    assert(!ParseHttpBaseUrl("http://127.0.0.1:8080#frag", ep, &err));

    const auto built = MakeServerAttachEndpoint("0.0.0.0", 8085, "tok123");
    assert(built.url == "http://127.0.0.1:8085" && built.apiKey == "tok123");

    // CRLF header injection guard in TuiHttpRequest
    TuiHttpEndpoint badKeyEp = built;
    badKeyEp.apiKey = "tok\r\nInjected: 1";
    const auto r1 = TuiHttpRequest(badKeyEp, "GET", "/api/telemetry", {}, 200);
    assert(r1.status == 0 && !r1.error.empty());
    const auto r2 = TuiHttpRequest(built, "GET", "/api/telemetry\r\nBad: 1", {}, 200);
    assert(r2.status == 0 && !r2.error.empty());
}

void TestLiveLoopbackHttpPoller() {
#ifdef _WIN32
    WSADATA wsa{};
    ::WSAStartup(MAKEWORD(2, 2), &wsa);
    using SockT = SOCKET;
    constexpr SockT kBad = INVALID_SOCKET;
    auto closeFd = [](SockT s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
    using SockT = int;
    constexpr SockT kBad = -1;
    auto closeFd = [](SockT s) { if (s >= 0) ::close(s); };
#endif

    SockT listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(listenFd != kBad);
    int yes = 1;
#ifdef _WIN32
    ::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    ::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(::bind(listenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    assert(::listen(listenFd, 16) == 0);
    socklen_t len = sizeof(addr);
    assert(::getsockname(listenFd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    const uint16_t port = ntohs(addr.sin_port);

    std::atomic<bool> stopSrv{false};
    std::atomic<int> seenAuthCount{0};
    std::atomic<bool> updatedLogLevel{false};
    std::atomic<int64_t> serverUptimeS{42};
    std::thread srvThread([&] {
        while (!stopSrv.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            SockT cfd = ::accept(listenFd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd == kBad) break;
            if (stopSrv.load()) {
                closeFd(cfd);
                break;
            }
            char buf[4096];
            const int n = static_cast<int>(::recv(cfd, buf, sizeof(buf) - 1, 0));
            if (n > 0) {
                buf[n] = '\0';
                const std::string req(buf, static_cast<size_t>(n));
                if (req.find("Authorization: Bearer secret-key") != std::string::npos ||
                    req.find("authorization: Bearer secret-key") != std::string::npos) {
                    ++seenAuthCount;
                }
                std::string status = "200 OK";
                std::string body = "{}";
                if (req.find("GET /api/telemetry ") == 0) {
                    body = R"({"timestamp_ms":1765280001000,"uptime_s":)" + std::to_string(serverUptimeS.load()) + R"(,"model":{"id":"MockQwen","backend":"qwen4exp_nf4","kv_type":"bf16","context_tokens":8192,"max_sessions":4,"host":"127.0.0.1","port":)" + std::to_string(port) + R"(},"state":{"model_state":"generating","phase":"generating","active_requests":1},"speed":{"decode_tok_per_s":111.5,"prefill_tok_per_s":1800.0,"last_ttft_ms":35.0,"total_requests_served":5},"hardware":{"gpu_name":"Intel Arc A770","gpu_load_pct":95.0,"vram_used_bytes":14000000000,"vram_total_bytes":17179869184,"cpu_pct":20.0,"cpu_logical_cores":32,"ram_used_bytes":8000000000,"ram_total_bytes":68719476736},"engine":{"is_moe":true,"experts_vram":7224,"experts_ram":3016,"experts_total":10240,"mtp_enabled":false},"slots":[],"history":{"decode_tps":[110.0,111.5],"prefill_tps":[1800.0]},"recent_requests":[]})";
                } else if (req.find("GET /api/logs") == 0) {
                    if (serverUptimeS.load() < 10) {
                        body = R"({"latest_seq":1,"entries":[{"seq":1,"timestamp":"2026-12-09 21:05:00.000","level":"info","source":"http","message":"Restarted","numeric_level":1}]})";
                    } else if (req.find("since=5") != std::string::npos) {
                        body = R"({"latest_seq":6,"entries":[{"seq":6,"timestamp":"2026-12-09 21:00:01.000","level":"info","source":"worker:llm","message":"[DFlash2] step=10","numeric_level":1}]})";
                    } else {
                        body = R"({"latest_seq":5,"entries":[{"seq":5,"timestamp":"2026-12-09 21:00:00.000","level":"info","source":"http","message":"Listening","numeric_level":1}]})";
                    }
                } else if (req.find("GET /api/config ") == 0) {
                    body = std::string(R"({"config_path":"aila-server.json","restart_pending":false,"initializing":false,"active":{"immediate":{"log_level":")")
                         + (updatedLogLevel.load() ? "debug" : "info")
                         + R"("},"restart_required":{"sessions":4}},"saved":{"immediate":{"log_level":")"
                         + (updatedLogLevel.load() ? "debug" : "info")
                         + R"("},"restart_required":{"sessions":4}}})";
                } else if (req.find("POST /api/config ") == 0) {
                    updatedLogLevel.store(true);
                    body = R"({"config_path":"aila-server.json","restart_pending":false,"initializing":false,"active":{"immediate":{"log_level":"debug"},"restart_required":{"sessions":4}},"saved":{"immediate":{"log_level":"debug"},"restart_required":{"sessions":4}}})";
                } else if (req.find("POST /api/restart ") == 0) {
                    status = "202 Accepted";
                    body = R"({"status":"restarting"})";
                }
                const std::string resp =
                    "HTTP/1.1 " + status + "\r\nContent-Type: application/json\r\nContent-Length: "
                    + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                ::send(cfd, resp.data(), static_cast<int>(resp.size()), 0);
            }
            closeFd(cfd);
        }
    });

    const auto ep = MakeServerAttachEndpoint("127.0.0.1", port, "secret-key");
    TuiServerPoller poller(ep);
    TuiSnapshot snap;
    assert(poller.Poll(snap, true, 1500));
    assert(snap.connected && !snap.isDemo);
    assert(snap.modelId == "MockQwen");
    assert(snap.decodeTokPerS > 111.0);
    assert(snap.logs.size() == 1 && snap.logs[0].seq == 5);
    assert(snap.config.valid && snap.config.items.size() >= 2);
    assert(seenAuthCount.load() >= 3);

    // Second poll fetches incremental since=5 and picks up [DFlash2] log badge
    assert(poller.Poll(snap, false, 1500));
    assert(snap.logs.size() == 2 && snap.logs[1].seq == 6);
    assert(snap.speculativeLabel == "DFlash 2");

    // Test POST /api/config
    Json::Value patch(Json::objectValue);
    patch["immediate"]["log_level"] = "debug";
    std::string notice;
    assert(poller.PostConfigPatch(patch, snap, notice, 1500));
    assert(updatedLogLevel.load());
    assert(!snap.config.restartPending);

    // Test POST /api/restart
    assert(poller.PostRestart(notice, 1500));

    // Uptime regression resets log session cleanly (P1 #9)
    serverUptimeS.store(1);
    assert(poller.Poll(snap, false, 1500));
    assert(snap.logs.size() == 1 && snap.logs[0].seq == 1 && snap.logs[0].message == "Restarted");

    // Cleanly wake & join mock server
    stopSrv.store(true);
    TuiHttpRequest(ep, "GET", "/api/telemetry", {}, 200);
    srvThread.join();
    closeFd(listenFd);

    // Polling closed port cleanly marks disconnected instead of throwing
    assert(!poller.Poll(snap, false, 300));
    assert(!snap.connected && !snap.errorMessage.empty());
}

void TestHttpWireProtocolEdgeCases() {
#ifdef _WIN32
    WSADATA wsa{};
    ::WSAStartup(MAKEWORD(2, 2), &wsa);
    using SockT = SOCKET;
    constexpr SockT kBad = INVALID_SOCKET;
    auto closeFd = [](SockT s) { if (s != INVALID_SOCKET) ::closesocket(s); };
#else
    using SockT = int;
    constexpr SockT kBad = -1;
    auto closeFd = [](SockT s) { if (s >= 0) ::close(s); };
#endif

    SockT listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(listenFd != kBad);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    assert(::bind(listenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    assert(::listen(listenFd, 16) == 0);
    socklen_t len = sizeof(addr);
    assert(::getsockname(listenFd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    const uint16_t port = ntohs(addr.sin_port);

    const std::string embeddedPayload = "before\r\n0\r\n\r\nafter";
    std::ostringstream oss;
    oss << std::hex << embeddedPayload.size();
    const std::string embeddedHexLen = oss.str();

    std::vector<std::string> rawResponses = {
        // 0: empty chunked body
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n",
        // 1: chunk containing literal \r\n0\r\n\r\n + X-Content-Length + multi-space Transfer-Encoding + trailer
        "HTTP/1.1 200 OK\r\nX-Content-Length: 0\r\nTransfer-Encoding:   CHUNKED\r\nConnection: close\r\n\r\n"
            + embeddedHexLen + "\r\n" + embeddedPayload + "\r\n0\r\nX-Trailer: done\r\n\r\n",
        // 2: malformed huge chunk size
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nfffffffffffffff0\r\nabc\r\n",
        // 3: truncated Content-Length
        "HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort",
        // 4: conflicting duplicate Content-Length
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
    };

    std::thread srv([&] {
        for (const auto& raw : rawResponses) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            SockT cfd = ::accept(listenFd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd == kBad) break;
            char reqBuf[1024];
            (void)::recv(cfd, reqBuf, sizeof(reqBuf), 0);
            ::send(cfd, raw.data(), static_cast<int>(raw.size()), 0);
            closeFd(cfd);
        }
    });

    const auto ep = MakeServerAttachEndpoint("127.0.0.1", port);
    {
        const auto r = TuiHttpRequest(ep, "GET", "/case0", {}, 1500);
        assert(r.error.empty() && r.status == 200 && r.body.empty());
    }
    {
        const auto r = TuiHttpRequest(ep, "GET", "/case1", {}, 1500);
        assert(r.error.empty() && r.status == 200 && r.body == embeddedPayload);
    }
    {
        const auto r = TuiHttpRequest(ep, "GET", "/case2", {}, 1500);
        assert(r.status == 0 && !r.error.empty());
    }
    {
        const auto r = TuiHttpRequest(ep, "GET", "/case3", {}, 1500);
        assert(r.status == 0 && !r.error.empty());
    }
    {
        const auto r = TuiHttpRequest(ep, "GET", "/case4", {}, 1500);
        assert(r.status == 0 && !r.error.empty());
    }

    srv.join();
    closeFd(listenFd);
}

void TestMultiGpuTelemetryAndRendering() {
    auto makeBase = []() {
        Json::Value root(Json::objectValue);
        root["timestamp_ms"] = Json::Int64(1765280001000LL);
        root["uptime_s"] = Json::Int64(120);
        root["model"]["id"] = "Qwen4-35B-A3B-BNB-NF4";
        root["model"]["backend"] = "qwen4exp_nf4";
        root["model"]["kv_type"] = "int8";
        root["model"]["context_tokens"] = 262144;
        root["model"]["max_sessions"] = 4;
        root["model"]["host"] = "127.0.0.1";
        root["model"]["port"] = 8080;
        root["state"]["model_state"] = "generating";
        root["state"]["active_requests"] = 1;
        root["speed"]["decode_tok_per_s"] = 52.5;
        root["hardware"]["gpu_name"] = "Intel(R) Arc(TM) A770 Graphics";
        root["hardware"]["vram_used_bytes"] = Json::UInt64(14ULL * 1024ULL * 1024ULL * 1024ULL);
        root["hardware"]["vram_total_bytes"] = Json::UInt64(16ULL * 1024ULL * 1024ULL * 1024ULL);
        Json::Value slot(Json::objectValue);
        slot["slot"] = 1;
        slot["worker_index"] = 1;
        slot["state"] = "generating";
        slot["context_used"] = 4096;
        slot["context_capacity"] = 262144;
        root["slots"].append(slot);
        return root;
    };

    TuiViewState state;
    // Single GPU: no MULTI-GPU TOPOLOGY section
    {
        TuiSnapshot snap;
        assert(ParseTelemetryJson(makeBase(), snap));
        const std::string plain = StripAnsi(RenderTuiFrame(snap, state, 120, 36));
        assert(plain.find("MULTI-GPU TOPOLOGY") == std::string::npos);
        CheckFrameExactGeometry(snap, state, 120, 36);
    }

    // PP mode
    {
        Json::Value root = makeBase();
        root["model"]["pp_mode"] = true;
        root["model"]["pp_stages"] = 2;
        root["model"]["pp_devices"].append("0");
        root["model"]["pp_devices"].append("1");
        root["model"]["pp_stage_layers"] = "20,20";
        TuiSnapshot snap;
        assert(ParseTelemetryJson(root, snap));
        assert(snap.ppMode && snap.ppStages == 2 && snap.ppDevices.size() == 2);
        const std::string plain = StripAnsi(RenderTuiFrame(snap, state, 120, 36));
        assert(plain.find("PP x2") != std::string::npos);
        assert(plain.find("MULTI-GPU TOPOLOGY") != std::string::npos);
        CheckFrameExactGeometry(snap, state, 120, 36);
        CheckFrameExactGeometry(snap, state, 160, 44);
        CheckFrameExactGeometry(snap, state, 90, 28);
        const std::string pp144 = StripAnsi(RenderTuiFrame(snap, state, 144, 40));
        for (const auto& line : SplitLines(pp144)) {
            if (line.find("MULTI-GPU TOPOLOGY") != std::string::npos ||
                line.find("STAGES S0:0") != std::string::npos) {
                assert(line.find('~') == std::string::npos);
            }
        }
        CheckFrameExactGeometry(snap, state, 144, 40);
    }

    // DP mode
    {
        Json::Value root = makeBase();
        root["model"]["dp_size"] = 2;
        for (int i = 0; i < 2; ++i) {
            Json::Value w(Json::objectValue);
            w["index"] = i;
            w["role"] = "unified";
            w["device_selector"] = "level_zero:" + std::to_string(i);
            w["status"] = "ready";
            w["active_requests"] = i;
            w["max_sessions"] = 2;
            w["usm_device_bytes"] = Json::UInt64(13ULL * 1024ULL * 1024ULL * 1024ULL);
            root["workers"].append(w);
        }
        TuiSnapshot snap;
        assert(ParseTelemetryJson(root, snap));
        assert(snap.dpSize == 2 && snap.workers.size() == 2);
        const std::string plain = StripAnsi(RenderTuiFrame(snap, state, 120, 36));
        assert(plain.find("DP x2") != std::string::npos);
        assert(plain.find("MULTI-GPU TOPOLOGY") != std::string::npos);
        CheckFrameExactGeometry(snap, state, 120, 36);
        state.plainMode = true;
        CheckFrameExactGeometry(snap, state, 120, 36);
        state.plainMode = false;
    }

    // PD mode
    {
        Json::Value root = makeBase();
        root["model"]["dp_size"] = 2;
        root["model"]["pd_mode"] = true;
        root["model"]["prefill_workers"] = 1;
        root["model"]["decode_workers"] = 1;
        root["model"]["healthy_prefill_workers"] = 1;
        root["model"]["healthy_decode_workers"] = 1;
        root["model"]["pd_routed_requests"] = 5;
        root["model"]["pd_bypassed_requests"] = 2;
        root["model"]["pd_fallback_requests"] = 0;
        root["model"]["pd_last_transfer_bytes"] = Json::UInt64(154ULL * 1024ULL * 1024ULL);
        root["model"]["pd_last_transfer_ms"] = 100.5;
        Json::Value w0(Json::objectValue);
        w0["index"] = 0; w0["role"] = "prefill"; w0["device_selector"] = "level_zero:0";
        w0["status"] = "ready"; w0["active_requests"] = 0; w0["max_sessions"] = 1;
        Json::Value w1(Json::objectValue);
        w1["index"] = 1; w1["role"] = "decode"; w1["device_selector"] = "level_zero:1";
        w1["status"] = "ready"; w1["active_requests"] = 1; w1["max_sessions"] = 4;
        w1["live_decode_tok_per_s"] = 52.5;
        root["workers"].append(w0);
        root["workers"].append(w1);
        TuiSnapshot snap;
        assert(ParseTelemetryJson(root, snap));
        assert(snap.pdMode && snap.pdRoutedRequests == 5 && snap.slots[0].workerIndex == 1);
        const std::string plain = StripAnsi(RenderTuiFrame(snap, state, 120, 38));
        assert(plain.find("PD 1P1D") != std::string::npos);
        assert(plain.find("PREFILL") != std::string::npos);
        assert(plain.find("DECODE") != std::string::npos);
        assert(plain.find("MULTI-GPU TOPOLOGY") != std::string::npos);
        CheckFrameExactGeometry(snap, state, 120, 38);
        CheckFrameExactGeometry(snap, state, 160, 44);
        CheckFrameExactGeometry(snap, state, 90, 28);
        // Verify zero diagonal-seam '~' clipping on 144x40 PD topology rows
        const std::string pd144 = StripAnsi(RenderTuiFrame(snap, state, 144, 40));
        for (const auto& line : SplitLines(pd144)) {
            if (line.find("MULTI-GPU TOPOLOGY") != std::string::npos ||
                line.find("W0 PREFILL") != std::string::npos ||
                line.find("W1 DECODE") != std::string::npos ||
                line.find("PD routed") != std::string::npos) {
                assert(line.find('~') == std::string::npos);
            }
        }
        CheckFrameExactGeometry(snap, state, 144, 40);
    }

    // Multi-GPU hardware.gpus telemetry rendering (full + compact)
    {
        Json::Value root = makeBase();
        root["model"]["pp_mode"] = true;
        root["model"]["pp_stages"] = 2;
        root["model"]["pp_devices"].append("0");
        root["model"]["pp_devices"].append("1");
        root["model"]["pp_stage_layers"] = "20,20";
        root["hardware"]["gpu_name"] = "2x Intel(R) Arc(TM) A770 Graphics";
        root["hardware"]["gpu_load_pct"] = 72.0;
        root["hardware"]["vram_used_bytes"] = Json::UInt64(27ULL * 1024ULL * 1024ULL * 1024ULL);
        root["hardware"]["vram_total_bytes"] = Json::UInt64(32ULL * 1024ULL * 1024ULL * 1024ULL);
        for (int gi = 0; gi < 2; ++gi) {
            Json::Value g(Json::objectValue);
            g["index"] = gi;
            g["name"] = "Intel(R) Arc(TM) A770 Graphics";
            g["load_pct"] = (gi == 0) ? 80.0 : 64.0;
            g["vram_used_bytes"] = Json::UInt64((gi == 0 ? 14ULL : 13ULL) * 1024ULL * 1024ULL * 1024ULL);
            g["vram_total_bytes"] = Json::UInt64(16ULL * 1024ULL * 1024ULL * 1024ULL);
            root["hardware"]["gpus"].append(g);
        }
        TuiSnapshot snap;
        assert(ParseTelemetryJson(root, snap));
        assert(snap.gpus.size() == 2 && snap.gpus[0].hasLoad && snap.gpus[1].hasLoad);
        const std::string f144 = StripAnsi(RenderTuiFrame(snap, state, 144, 40));
        assert(f144.find("GPU0") != std::string::npos);
        assert(f144.find("GPU1") != std::string::npos);
        assert(f144.find("27.0/32.0G") != std::string::npos);
        for (const auto& line : SplitLines(f144)) {
            if (line.find("GPU0") != std::string::npos ||
                line.find("GPU1") != std::string::npos ||
                line.find("27.0/32.0G") != std::string::npos) {
                assert(line.find('~') == std::string::npos);
            }
        }
        CheckFrameExactGeometry(snap, state, 144, 40);
        CheckFrameExactGeometry(snap, state, 120, 36);
        CheckFrameExactGeometry(snap, state, 90, 28);
        TuiViewState cmpState = state;
        cmpState.compactBanner = true;
        const std::string fc = StripAnsi(RenderTuiFrame(snap, cmpState, 120, 32));
        assert(fc.find("G0 80%") != std::string::npos && fc.find("G1 64%") != std::string::npos);
        CheckFrameExactGeometry(snap, cmpState, 120, 32);
    }
}

} // namespace

int main() {
    TestUtf8DisplayWidth();
    TestTelemetryJsonParsing();
    TestGeometryAcrossViewsAndSizes();
    TestKeyHandling();
    TestUrlParsingAndAttachHelpers();
    TestLiveLoopbackHttpPoller();
    TestHttpWireProtocolEdgeCases();
    TestMultiGpuTelemetryAndRendering();
    {
        // Runtime VRAM yield + Tiered State Cache tab rendering & parsing
        Json::Value root(Json::objectValue);
        root["timestamp_ms"] = Json::Int64(1765280005000LL);
        root["uptime_s"] = Json::Int64(420);
        root["model"]["id"] = "Qwen4-35B-A3B-BNB-NF4";
        root["model"]["backend"] = "qwen4exp_nf4";
        root["model"]["kv_type"] = "int8";
        root["model"]["context_tokens"] = 32768;
        root["model"]["max_sessions"] = 4;
        root["model"]["host"] = "127.0.0.1";
        root["model"]["port"] = 8080;
        root["state"]["model_state"] = "idle";
        root["runtime"]["state"] = "suspended";
        root["runtime"]["level"] = "full_vram_yield";
        root["runtime"]["auto_resume"] = false;
        root["runtime"]["lease_id"] = "lease-comfy-01";
        root["runtime"]["reason"] = "comfyui";
        root["runtime"]["lease_remaining_ms"] = Json::UInt64(90000u);
        root["runtime"]["preserved_sessions"] = Json::UInt64(2u);
        root["runtime"]["vram_before_bytes"] = Json::UInt64(14ULL * 1024ULL * 1024ULL * 1024ULL);
        root["runtime"]["vram_after_bytes"] = Json::UInt64(128ULL * 1024ULL * 1024ULL);
        root["runtime"]["vram_reclaimed_bytes"] = Json::UInt64(14200ULL * 1024ULL * 1024ULL);
        root["state_cache"]["enabled"] = true;
        root["state_cache"]["ram_enabled"] = true;
        root["state_cache"]["disk_enabled"] = true;
        root["state_cache"]["ram_max_bytes"] = Json::UInt64(4ULL * 1024ULL * 1024ULL * 1024ULL);
        root["state_cache"]["ram_used_bytes"] = Json::UInt64(512ULL * 1024ULL * 1024ULL);
        root["state_cache"]["ram_entries"] = Json::UInt64(1u);
        root["state_cache"]["disk_max_bytes"] = Json::UInt64(16ULL * 1024ULL * 1024ULL * 1024ULL);
        root["state_cache"]["disk_used_bytes"] = Json::UInt64(1024ULL * 1024ULL * 1024ULL);
        root["state_cache"]["disk_entries"] = Json::UInt64(2u);
        root["state_cache"]["restore_hits"] = Json::UInt64(7u);
        Json::Value ent(Json::objectValue);
        ent["id"] = Json::UInt64(42u);
        ent["tier"] = "ram+disk";
        ent["token_count"] = Json::UInt64(8192u);
        ent["byte_size"] = Json::UInt64(256ULL * 1024ULL * 1024ULL);
        ent["hit_count"] = Json::UInt64(3u);
        ent["pinned"] = true;
        ent["yield_preserved"] = true;
        root["state_cache"]["entries"].append(ent);

        TuiSnapshot snap;
        assert(ParseTelemetryJson(root, snap));
        assert(snap.runtime.available && snap.runtime.state == "suspended");
        assert(snap.runtime.leaseId == "lease-comfy-01");
        assert(snap.stateCache.available && snap.stateCache.entries.size() == 1 && snap.stateCache.entries[0].pinned);

        TuiViewState st;
        assert(HandleTuiKey('5', st, nullptr));
        assert(st.activeTab == TuiTab::Cache);
        const std::string f120 = StripAnsi(RenderTuiFrame(snap, st, 120, 36));
        assert(f120.find("TIERED KV / SESSION STATE CACHE") != std::string::npos);
        assert(f120.find("VRAM YIELD LIFECYCLE") != std::string::npos);
        assert(f120.find("#42") != std::string::npos);
        assert(f120.find("SUSPENDED") != std::string::npos);
        CheckFrameExactGeometry(snap, st, 120, 36);
        CheckFrameExactGeometry(snap, st, 144, 40);
        CheckFrameExactGeometry(snap, st, 90, 28);
        st.compactBanner = true;
        CheckFrameExactGeometry(snap, st, 80, 24);
    }
    std::cout << "AilaTuiDashboardTests: ALL PASS\n";
    return 0;
}
