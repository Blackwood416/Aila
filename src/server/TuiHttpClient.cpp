#include "server/TuiHttpClient.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <WinSock2.h>
#include <WS2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>

namespace aila::server::tui {

namespace {

std::string TrimSv(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string LowerAscii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string FormatAuthorityHost(std::string_view host) {
    if (host.find(':') != std::string_view::npos && (host.empty() || host.front() != '[')) {
        return "[" + std::string(host) + "]";
    }
    return std::string(host);
}

#ifdef _WIN32
void EnsureWinsock() {
    static std::once_flag once;
    std::call_once(once, [] {
        WSADATA wsa{};
        ::WSAStartup(MAKEWORD(2, 2), &wsa);
    });
}
using NativeSock = SOCKET;
constexpr NativeSock kInvalidSock = INVALID_SOCKET;
void CloseSock(NativeSock s) {
    if (s != INVALID_SOCKET) ::closesocket(s);
}
#else
using NativeSock = int;
constexpr NativeSock kInvalidSock = -1;
void CloseSock(NativeSock s) {
    if (s >= 0) ::close(s);
}
#endif

bool SetNonBlocking(NativeSock s, bool nb) {
#ifdef _WIN32
    u_long mode = nb ? 1UL : 0UL;
    return ::ioctlsocket(s, FIONBIO, &mode) == 0;
#else
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    const int next = nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return ::fcntl(s, F_SETFL, next) == 0;
#endif
}

int LastSockError() {
#ifdef _WIN32
    return ::WSAGetLastError();
#else
    return errno;
#endif
}

bool IsConnectInProgress(int err) {
#ifdef _WIN32
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS || err == WSAEALREADY;
#else
    return err == EINPROGRESS || err == EWOULDBLOCK;
#endif
}

bool WaitSockEvent(NativeSock s, bool forWrite, int timeoutMs) {
    if (timeoutMs <= 0) timeoutMs = 1;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = forWrite ? POLLWRNORM : POLLRDNORM;
    const int rc = ::WSAPoll(&pfd, 1, timeoutMs);
    if (rc <= 0) return false;
    return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0 &&
           (pfd.revents & (forWrite ? POLLWRNORM : (POLLRDNORM | POLLHUP))) != 0;
#else
    pollfd pfd{};
    pfd.fd = s;
    pfd.events = forWrite ? POLLOUT : POLLIN;
    const int rc = ::poll(&pfd, 1, timeoutMs);
    if (rc <= 0) return false;
    if (forWrite) {
        return (pfd.revents & (POLLERR | POLLNVAL)) == 0 && (pfd.revents & POLLOUT) != 0;
    }
    return (pfd.revents & (POLLIN | POLLHUP)) != 0;
#endif
}

bool ConnectWithTimeout(const std::string& host, uint16_t port, int timeoutMs, NativeSock& sockOut, std::string& errOut) {
#ifdef _WIN32
    EnsureWinsock();
#endif
    sockOut = kInvalidSock;

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string portStr = std::to_string(port);
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(host.c_str(), portStr.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        errOut = "Cannot resolve " + host + ":" + portStr;
        if (res) ::freeaddrinfo(res);
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        const auto elapsed = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
        const int rem = std::max(50, timeoutMs - elapsed);

        NativeSock s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s == kInvalidSock) continue;

        SetNonBlocking(s, true);
        const int crc = ::connect(s, rp->ai_addr, static_cast<int>(rp->ai_addrlen));
        bool ok = false;
        if (crc == 0) {
            ok = true;
        } else if (IsConnectInProgress(LastSockError())) {
            if (WaitSockEvent(s, true, rem)) {
                int soErr = 0;
#ifdef _WIN32
                int slen = sizeof(soErr);
                if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&soErr), &slen) == 0 && soErr == 0) {
                    ok = true;
                }
#else
                socklen_t slen = sizeof(soErr);
                if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &soErr, &slen) == 0 && soErr == 0) {
                    ok = true;
                }
#endif
            }
        }
        if (ok) {
            sockOut = s;
            ::freeaddrinfo(res);
            return true;
        }
        CloseSock(s);
    }

    ::freeaddrinfo(res);
    errOut = "Connection refused/timeout (" + FormatAuthorityHost(host) + ":" + portStr + ")";
    return false;
}

bool SendAll(NativeSock s, std::string_view data, int timeoutMs, std::string& errOut) {
    size_t sent = 0;
    const auto start = std::chrono::steady_clock::now();
    while (sent < data.size()) {
        const auto elapsed = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
        const int rem = timeoutMs - elapsed;
        if (rem <= 0 || !WaitSockEvent(s, true, rem)) {
            errOut = "HTTP send timeout";
            return false;
        }
#ifdef _WIN32
        const int n = ::send(s, data.data() + sent, static_cast<int>(data.size() - sent), 0);
#else
        const ssize_t n = ::send(s, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
#endif
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else {
            const int err = LastSockError();
#ifdef _WIN32
            if (err == WSAEWOULDBLOCK) continue;
#else
            if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK) continue;
#endif
            errOut = "HTTP send failed";
            return false;
        }
    }
    return true;
}

bool DecodeChunked(std::string_view raw, std::string& decodedOut) {
    decodedOut.clear();
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) return false;
        std::string sizeHex(raw.substr(pos, crlf - pos));
        const size_t semi = sizeHex.find(';');
        if (semi != std::string::npos) sizeHex.resize(semi);
        sizeHex = TrimSv(sizeHex);
        if (sizeHex.empty()) return false;
        char* endPtr = nullptr;
        const unsigned long long chunkLen = std::strtoull(sizeHex.c_str(), &endPtr, 16);
        if (endPtr == sizeHex.c_str()) return false;
        pos = crlf + 2;
        if (chunkLen == 0) {
            return true;
        }
        if (pos + chunkLen + 2 > raw.size()) return false;
        decodedOut.append(raw.substr(pos, static_cast<size_t>(chunkLen)));
        pos += static_cast<size_t>(chunkLen) + 2;
    }
    return false;
}

bool ParseHttpJson(std::string_view body, Json::Value& out, std::string& errOut) {
    Json::CharReaderBuilder rb;
    rb["collectComments"] = false;
    std::string errs;
    std::istringstream iss{std::string(body)};
    if (!Json::parseFromStream(rb, iss, &out, &errs)) {
        errOut = "Invalid JSON response";
        return false;
    }
    return true;
}

std::string ExtractApiErrorMessage(const TuiHttpResponse& resp) {
    if (!resp.error.empty()) return resp.error;
    Json::Value root;
    std::string parseErr;
    if (ParseHttpJson(resp.body, root, parseErr) && root.isObject()) {
        if (root["error"].isObject() && root["error"]["message"].isString()) {
            return root["error"]["message"].asString();
        }
        if (root["message"].isString()) return root["message"].asString();
    }
    return "HTTP " + std::to_string(resp.status);
}

std::string SerializeCompactJson(const Json::Value& v) {
    Json::StreamWriterBuilder wb;
    wb["indentation"] = "";
    return Json::writeString(wb, v);
}

} // namespace

std::string NormalizeConnectHost(std::string_view host) {
    std::string clean = TrimSv(host);
    if (clean.size() >= 2 && clean.front() == '[' && clean.back() == ']') {
        clean = clean.substr(1, clean.size() - 2);
    }
    if (clean.empty() || clean == "0.0.0.0") return "127.0.0.1";
    if (clean == "::" || clean == "0:0:0:0:0:0:0:0") return "::1";
    return clean;
}

TuiHttpEndpoint MakeServerAttachEndpoint(std::string_view host, uint16_t port, std::string_view apiKey) {
    TuiHttpEndpoint ep;
    ep.host = NormalizeConnectHost(host);
    ep.port = (port == 0) ? 8080 : port;
    ep.apiKey = std::string(apiKey);
    ep.url = "http://" + FormatAuthorityHost(ep.host) + ":" + std::to_string(ep.port);
    return ep;
}

bool ParseHttpBaseUrl(std::string_view url, TuiHttpEndpoint& out, std::string* errorOut) {
    auto setErr = [&](std::string msg) {
        if (errorOut) *errorOut = std::move(msg);
        return false;
    };
    std::string s = TrimSv(url);
    if (s.empty()) return setErr("Server URL cannot be empty");

    bool explicitScheme = false;
    if (const size_t schemePos = s.find("://"); schemePos != std::string::npos) {
        const std::string scheme = LowerAscii(s.substr(0, schemePos));
        if (scheme == "https") {
            return setErr("Only plaintext http:// URLs are supported (https:// is not supported)");
        }
        if (scheme != "http") {
            return setErr("Unsupported URL scheme '" + scheme + "://' (expected http://)");
        }
        s = s.substr(schemePos + 3);
        explicitScheme = true;
    }

    std::string authority = s;
    std::string basePath;
    if (const size_t slashPos = s.find('/'); slashPos != std::string::npos) {
        authority = s.substr(0, slashPos);
        basePath = s.substr(slashPos);
        while (!basePath.empty() && basePath.back() == '/') basePath.pop_back();
    }
    if (authority.empty()) return setErr("Missing host in URL");
    if (authority.find('@') != std::string::npos) return setErr("URL userinfo (@) is not supported");

    std::string host;
    uint16_t port = explicitScheme ? 80 : 8080;
    if (authority.front() == '[') {
        const size_t closeBr = authority.find(']');
        if (closeBr == std::string::npos) return setErr("Invalid IPv6 host bracket in URL");
        host = authority.substr(1, closeBr - 1);
        const std::string rest = authority.substr(closeBr + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || rest.size() == 1) return setErr("Invalid port after IPv6 host");
            char* endp = nullptr;
            const long p = std::strtol(rest.c_str() + 1, &endp, 10);
            if (*endp != '\0' || p < 1 || p > 65535) return setErr("Invalid HTTP port (expected 1..65535)");
            port = static_cast<uint16_t>(p);
        }
    } else {
        const size_t colonPos = authority.rfind(':');
        if (colonPos != std::string::npos) {
            host = authority.substr(0, colonPos);
            const std::string pStr = authority.substr(colonPos + 1);
            if (pStr.empty()) return setErr("Empty port in URL");
            char* endp = nullptr;
            const long p = std::strtol(pStr.c_str(), &endp, 10);
            if (*endp != '\0' || p < 1 || p > 65535) return setErr("Invalid HTTP port (expected 1..65535)");
            port = static_cast<uint16_t>(p);
        } else {
            host = authority;
        }
    }

    host = NormalizeConnectHost(host);
    if (host.empty()) return setErr("Missing host in URL");

    out.host = host;
    out.port = port;
    out.basePath = basePath;
    out.url = "http://" + FormatAuthorityHost(out.host) + ":" + std::to_string(out.port) + out.basePath;
    return true;
}

TuiHttpResponse TuiHttpRequest(const TuiHttpEndpoint& endpoint,
                               std::string_view method,
                               std::string_view pathAndQuery,
                               std::string_view jsonBody,
                               int timeoutMs) {
    TuiHttpResponse resp;
    if (endpoint.host.empty() || endpoint.port == 0) {
        resp.error = "Invalid HTTP endpoint";
        return resp;
    }

    NativeSock sock = kInvalidSock;
    const auto start = std::chrono::steady_clock::now();
    if (!ConnectWithTimeout(endpoint.host, endpoint.port, timeoutMs, sock, resp.error)) {
        return resp;
    }

    std::string reqPath = endpoint.basePath;
    if (pathAndQuery.empty() || pathAndQuery.front() != '/') reqPath.push_back('/');
    reqPath.append(pathAndQuery);

    std::ostringstream req;
    req << method << ' ' << reqPath << " HTTP/1.1\r\n"
        << "Host: " << FormatAuthorityHost(endpoint.host) << ':' << endpoint.port << "\r\n"
        << "Accept: application/json\r\n"
        << "Connection: close\r\n";
    if (!endpoint.apiKey.empty()) {
        req << "Authorization: Bearer " << endpoint.apiKey << "\r\n";
    }
    if (!jsonBody.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << jsonBody.size() << "\r\n";
    }
    req << "\r\n";
    if (!jsonBody.empty()) {
        req.write(jsonBody.data(), static_cast<std::streamsize>(jsonBody.size()));
    }

    const std::string reqStr = req.str();
    const auto elapsedSend = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
    if (!SendAll(sock, reqStr, std::max(50, timeoutMs - elapsedSend), resp.error)) {
        CloseSock(sock);
        return resp;
    }

    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdrEnd = std::string::npos;
    int64_t contentLength = -1;
    bool chunked = false;
    bool headersParsed = false;

    while (true) {
        const auto elapsed = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
        const int rem = timeoutMs - elapsed;
        if (rem <= 0) {
            if (!headersParsed) resp.error = "HTTP response timeout";
            break;
        }
        if (!WaitSockEvent(sock, false, rem)) {
            if (!headersParsed) resp.error = "HTTP response timeout";
            break;
        }
#ifdef _WIN32
        const int nr = ::recv(sock, buf, sizeof(buf), 0);
#else
        const ssize_t nr = ::recv(sock, buf, sizeof(buf), 0);
#endif
        if (nr > 0) {
            raw.append(buf, static_cast<size_t>(nr));
            if (!headersParsed) {
                const size_t sep = raw.find("\r\n\r\n");
                if (sep != std::string::npos) {
                    headersParsed = true;
                    hdrEnd = sep + 4;
                    const std::string hdrBlock = LowerAscii(std::string_view(raw).substr(0, sep));
                    const size_t firstCr = raw.find("\r\n");
                    const std::string statusLine = raw.substr(0, firstCr);
                    const size_t sp1 = statusLine.find(' ');
                    if (sp1 != std::string::npos) {
                        resp.status = std::atoi(statusLine.c_str() + sp1 + 1);
                    }
                    if (hdrBlock.find("transfer-encoding: chunked") != std::string::npos) {
                        chunked = true;
                    } else if (const size_t clPos = hdrBlock.find("content-length:"); clPos != std::string::npos) {
                        contentLength = std::strtoll(hdrBlock.c_str() + clPos + 15, nullptr, 10);
                    }
                }
            }
            if (headersParsed) {
                if (!chunked && contentLength >= 0 &&
                    static_cast<int64_t>(raw.size() - hdrEnd) >= contentLength) {
                    break;
                }
                if (chunked && raw.find("\r\n0\r\n\r\n", hdrEnd) != std::string::npos) {
                    break;
                }
            }
        } else if (nr == 0) {
            break;
        } else {
            const int err = LastSockError();
#ifdef _WIN32
            if (err == WSAEWOULDBLOCK) continue;
#else
            if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK) continue;
#endif
            if (!headersParsed) resp.error = "HTTP read failed";
            break;
        }
    }

    CloseSock(sock);
    if (!headersParsed) {
        if (resp.error.empty()) resp.error = "Incomplete HTTP response";
        return resp;
    }

    const std::string_view bodyView = std::string_view(raw).substr(hdrEnd);
    if (chunked) {
        if (!DecodeChunked(bodyView, resp.body)) {
            resp.error = "Malformed chunked HTTP body";
            resp.body.clear();
        }
    } else if (contentLength >= 0 && bodyView.size() >= static_cast<size_t>(contentLength)) {
        resp.body.assign(bodyView.substr(0, static_cast<size_t>(contentLength)));
    } else {
        resp.body.assign(bodyView);
    }
    return resp;
}

TuiServerPoller::TuiServerPoller(TuiHttpEndpoint endpoint)
    : endpoint_(std::move(endpoint)) {}

void TuiServerPoller::ResetSession() noexcept {
    latestSeq_ = 0;
    pollCounter_ = 0;
    hasLogsBaseline_ = false;
    hasConfig_ = false;
    detectedDFlash2_ = false;
}

bool TuiServerPoller::Poll(TuiSnapshot& snap, bool forceConfig, int timeoutMs) {
    snap.isDemo = false;
    snap.endpointLabel = FormatAuthorityHost(endpoint_.host) + ":" + std::to_string(endpoint_.port);

    const TuiHttpResponse telResp = TuiHttpRequest(endpoint_, "GET", "/api/telemetry", {}, timeoutMs);
    if (telResp.status != 200) {
        snap.connected = false;
        snap.modelState = "error";
        snap.phase = "disconnected";
        snap.errorMessage = (telResp.status == 401 || telResp.status == 403)
            ? "Unauthorized (pass --api-key or AILA_SERVER_API_KEY)"
            : ExtractApiErrorMessage(telResp);
        return false;
    }

    Json::Value telRoot;
    std::string parseErr;
    if (!ParseHttpJson(telResp.body, telRoot, parseErr) || !ParseTelemetryJson(telRoot, snap)) {
        snap.connected = false;
        snap.modelState = "error";
        snap.errorMessage = parseErr.empty() ? "Invalid telemetry payload" : parseErr;
        return false;
    }
    snap.endpointLabel = FormatAuthorityHost(endpoint_.host) + ":" + std::to_string(endpoint_.port);
    if (detectedDFlash2_ && snap.speculativeLabel.empty()) {
        snap.speculativeLabel = "DFlash 2";
    }

    // Incremental logs
    const std::string logPath = hasLogsBaseline_
        ? ("/api/logs?since=" + std::to_string(latestSeq_) + "&limit=200")
        : "/api/logs?limit=200";
    const TuiHttpResponse logResp = TuiHttpRequest(endpoint_, "GET", logPath, {}, timeoutMs);
    if (logResp.status == 200) {
        Json::Value logRoot;
        std::string logErr;
        if (ParseHttpJson(logResp.body, logRoot, logErr)) {
            std::vector<TuiLogEntry> delta;
            uint64_t nextSeq = latestSeq_;
            if (ParseLogsJson(logRoot, delta, &nextSeq)) {
                if (hasLogsBaseline_ && delta.empty() && nextSeq < latestSeq_) {
                    // Server restarted with fresh sequence numbers: reset ring buffer and refetch.
                    snap.logs.clear();
                    latestSeq_ = 0;
                    hasLogsBaseline_ = false;
                    detectedDFlash2_ = false;
                    const TuiHttpResponse retryResp = TuiHttpRequest(endpoint_, "GET", "/api/logs?limit=200", {}, timeoutMs);
                    if (retryResp.status == 200 && ParseHttpJson(retryResp.body, logRoot, logErr)) {
                        ParseLogsJson(logRoot, delta, &nextSeq);
                    }
                }
                const uint64_t maxExisting = snap.logs.empty() ? 0 : snap.logs.back().seq;
                for (auto& entry : delta) {
                    if (entry.message.find("[DFlash2]") != std::string::npos ||
                        entry.message.find("DFlash2") != std::string::npos) {
                        detectedDFlash2_ = true;
                        snap.speculativeLabel = "DFlash 2";
                    }
                    if (!hasLogsBaseline_ || entry.seq > maxExisting) {
                        snap.logs.push_back(std::move(entry));
                    }
                }
                constexpr size_t kMaxCachedLogs = 500;
                if (snap.logs.size() > kMaxCachedLogs) {
                    snap.logs.erase(snap.logs.begin(), snap.logs.end() - static_cast<std::ptrdiff_t>(kMaxCachedLogs));
                }
                latestSeq_ = std::max(latestSeq_, nextSeq);
                hasLogsBaseline_ = true;
            }
        }
    }

    if (forceConfig || !hasConfig_ || (pollCounter_ % 8u) == 0u) {
        const TuiHttpResponse cfgResp = TuiHttpRequest(endpoint_, "GET", "/api/config", {}, timeoutMs);
        if (cfgResp.status == 200) {
            Json::Value cfgRoot;
            std::string cfgErr;
            if (ParseHttpJson(cfgResp.body, cfgRoot, cfgErr) && ParseConfigJson(cfgRoot, snap.config)) {
                hasConfig_ = true;
            }
        }
    }

    ++pollCounter_;
    return true;
}

bool TuiServerPoller::PostConfigPatch(const Json::Value& patch, TuiSnapshot& snap, std::string& noticeOut, int timeoutMs) {
    const std::string body = SerializeCompactJson(patch);
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/config", body, timeoutMs);
    if (resp.status != 200) {
        noticeOut = "Config update failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    Json::Value root;
    std::string parseErr;
    if (!ParseHttpJson(resp.body, root, parseErr) || !ParseConfigJson(root, snap.config)) {
        noticeOut = "Config updated (invalid response)";
        return false;
    }
    hasConfig_ = true;
    noticeOut = snap.config.restartPending ? "Config saved (restart pending)" : "Config updated";
    return true;
}

bool TuiServerPoller::PostRestart(std::string& noticeOut, int timeoutMs) {
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/restart", "{}", timeoutMs);
    if (resp.status != 200 && resp.status != 202) {
        noticeOut = "Restart failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    ResetSession();
    noticeOut = "Server restart requested";
    return true;
}

} // namespace aila::server::tui
