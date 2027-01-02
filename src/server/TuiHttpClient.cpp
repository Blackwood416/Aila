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
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>

namespace aila::server::tui {

namespace {

std::string TrimSv(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

bool HasControlOrWhitespace(std::string_view s) noexcept {
    for (unsigned char ch : s) {
        if (ch <= 0x20u || ch == 0x7Fu) return true;
    }
    return false;
}

bool HasControlChars(std::string_view s) noexcept {
    for (unsigned char ch : s) {
        if (ch < 0x20u || ch == 0x7Fu) return true;
    }
    return false;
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
    if (timeoutMs <= 0) return false;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = s;
    pfd.events = forWrite ? POLLWRNORM : POLLRDNORM;
    const int rc = ::WSAPoll(&pfd, 1, timeoutMs);
    if (rc <= 0) return false;
    if (forWrite) {
        return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0 && (pfd.revents & POLLWRNORM) != 0;
    }
    return (pfd.revents & (POLLERR | POLLNVAL)) == 0 && (pfd.revents & (POLLRDNORM | POLLHUP)) != 0;
#else
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (true) {
        const auto rem = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count());
        if (rem <= 0) return false;
        pollfd pfd{};
        pfd.fd = s;
        pfd.events = forWrite ? POLLOUT : POLLIN;
        const int rc = ::poll(&pfd, 1, rem);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        if (forWrite) {
            return (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0 && (pfd.revents & POLLOUT) != 0;
        }
        return (pfd.revents & (POLLERR | POLLNVAL)) == 0 && (pfd.revents & (POLLIN | POLLHUP)) != 0;
    }
#endif
}

bool ConnectWithTimeout(const std::string& host, uint16_t port, int timeoutMs, NativeSock& sockOut, std::string& errOut) {
#ifdef _WIN32
    EnsureWinsock();
#endif
    sockOut = kInvalidSock;
    if (timeoutMs <= 0) {
        errOut = "HTTP connect timeout";
        return false;
    }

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
        const int rem = timeoutMs - elapsed;
        if (rem <= 0) break;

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

bool ParseStrictDecSize(std::string_view s, uint64_t& out) noexcept {
    std::string trimmed = TrimSv(s);
    if (trimmed.empty()) return false;
    uint64_t val = 0;
    for (unsigned char ch : trimmed) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (val > (kMaxTuiHttpBodyBytes - digit) / 10u) return false;
        val = val * 10u + digit;
    }
    out = val;
    return true;
}

bool ParseStrictHexSize(std::string_view s, uint64_t& out) noexcept {
    if (const size_t semi = s.find(';'); semi != std::string_view::npos) {
        s = s.substr(0, semi);
    }
    std::string trimmed = TrimSv(s);
    if (trimmed.empty()) return false;
    uint64_t val = 0;
    for (unsigned char ch : trimmed) {
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') digit = static_cast<uint64_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') digit = static_cast<uint64_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') digit = static_cast<uint64_t>(ch - 'A' + 10);
        else return false;
        if (val > (kMaxTuiHttpBodyBytes - digit) / 16u) return false;
        val = val * 16u + digit;
    }
    out = val;
    return true;
}

// Single authoritative incremental/full chunked parser.
// Returns false on malformed chunked framing or oversized payload; sets *completeOut when the final zero chunk arrives.
bool TryDecodeChunked(std::string_view raw, std::string* decodedOut, bool& completeOut) {
    completeOut = false;
    if (decodedOut) decodedOut->clear();
    size_t pos = 0;
    size_t totalDecoded = 0;
    while (pos < raw.size()) {
        const size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) {
            return true; // Need more bytes
        }
        uint64_t chunkLen = 0;
        if (!ParseStrictHexSize(raw.substr(pos, crlf - pos), chunkLen)) {
            return false;
        }
        pos = crlf + 2;
        if (chunkLen == 0) {
            if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') {
                completeOut = true;
                return true;
            }
            if (raw.find("\r\n\r\n", pos) != std::string_view::npos) {
                completeOut = true;
                return true;
            }
            return true; // Need trailer terminator
        }
        if (chunkLen > kMaxTuiHttpBodyBytes || totalDecoded > kMaxTuiHttpBodyBytes - chunkLen) {
            return false;
        }
        const size_t chunkSz = static_cast<size_t>(chunkLen);
        if (raw.size() - pos < chunkSz + 2u) {
            return true; // Need more bytes
        }
        if (raw[pos + chunkSz] != '\r' || raw[pos + chunkSz + 1] != '\n') {
            return false;
        }
        if (decodedOut) {
            decodedOut->append(raw.substr(pos, chunkSz));
        }
        totalDecoded += chunkSz;
        pos += chunkSz + 2u;
    }
    return true;
}

bool ParseHttpResponseHeaders(std::string_view hdrBlock,
                              int& statusOut,
                              int64_t& contentLengthOut,
                              bool& chunkedOut,
                              std::string& errOut) {
    statusOut = 0;
    contentLengthOut = -1;
    chunkedOut = false;

    const size_t firstCr = hdrBlock.find("\r\n");
    const std::string_view statusLine = (firstCr == std::string_view::npos) ? hdrBlock : hdrBlock.substr(0, firstCr);
    if (statusLine.rfind("HTTP/1.", 0) != 0) {
        errOut = "Unsupported HTTP response status line";
        return false;
    }
    const size_t sp1 = statusLine.find(' ');
    if (sp1 == std::string_view::npos || sp1 + 1 >= statusLine.size()) {
        errOut = "Malformed HTTP status line";
        return false;
    }
    const std::string_view codeSv = statusLine.substr(sp1 + 1);
    int code = 0;
    const auto rc = std::from_chars(codeSv.data(), codeSv.data() + codeSv.size(), code);
    if (rc.ec != std::errc{} || code < 100 || code > 599) {
        errOut = "Invalid HTTP status code";
        return false;
    }
    if (firstCr == std::string_view::npos) {
        statusOut = code;
        return true;
    }
    size_t pos = firstCr + 2;
    while (pos < hdrBlock.size()) {
        const size_t nextCr = hdrBlock.find("\r\n", pos);
        const std::string_view line = (nextCr == std::string_view::npos)
            ? hdrBlock.substr(pos)
            : hdrBlock.substr(pos, nextCr - pos);
        pos = (nextCr == std::string_view::npos) ? hdrBlock.size() : (nextCr + 2);
        if (line.empty()) continue;

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string name = LowerAscii(TrimSv(line.substr(0, colon)));
        const std::string val = TrimSv(line.substr(colon + 1));

        if (name == "transfer-encoding") {
            size_t tpos = 0;
            while (tpos < val.size()) {
                const size_t comma = val.find(',', tpos);
                const std::string tok = LowerAscii(TrimSv(
                    comma == std::string::npos ? std::string_view(val).substr(tpos)
                                               : std::string_view(val).substr(tpos, comma - tpos)));
                if (tok == "chunked") chunkedOut = true;
                if (comma == std::string::npos) break;
                tpos = comma + 1;
            }
        } else if (name == "content-length") {
            uint64_t parsedLen = 0;
            if (!ParseStrictDecSize(val, parsedLen)) {
                errOut = "Invalid or oversized Content-Length";
                return false;
            }
            const int64_t signedLen = static_cast<int64_t>(parsedLen);
            if (contentLengthOut >= 0 && contentLengthOut != signedLen) {
                errOut = "Conflicting Content-Length headers";
                return false;
            }
            contentLengthOut = signedLen;
        }
    }
    statusOut = code;
    return true;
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
    if (HasControlOrWhitespace(s)) return setErr("Server URL cannot contain whitespace or control characters");
    if (s.find('?') != std::string::npos || s.find('#') != std::string::npos) {
        return setErr("Server base URL cannot contain query (?) or fragment (#)");
    }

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
            uint16_t parsedPort = 0;
            const auto rc = std::from_chars(rest.data() + 1, rest.data() + rest.size(), parsedPort);
            if (rc.ec != std::errc{} || rc.ptr != rest.data() + rest.size() || parsedPort < 1) {
                return setErr("Invalid HTTP port (expected 1..65535)");
            }
            port = parsedPort;
        }
    } else {
        const size_t colonPos = authority.rfind(':');
        if (colonPos != std::string::npos) {
            host = authority.substr(0, colonPos);
            const std::string pStr = authority.substr(colonPos + 1);
            if (pStr.empty()) return setErr("Empty port in URL");
            uint16_t parsedPort = 0;
            const auto rc = std::from_chars(pStr.data(), pStr.data() + pStr.size(), parsedPort);
            if (rc.ec != std::errc{} || rc.ptr != pStr.data() + pStr.size() || parsedPort < 1) {
                return setErr("Invalid HTTP port (expected 1..65535)");
            }
            port = parsedPort;
        } else {
            host = authority;
        }
    }

    host = NormalizeConnectHost(host);
    if (host.empty()) return setErr("Missing host in URL");
    if (HasControlOrWhitespace(host) || HasControlOrWhitespace(basePath)) {
        return setErr("URL contains invalid characters");
    }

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
    if (endpoint.host.empty() || endpoint.port == 0 ||
        HasControlOrWhitespace(endpoint.host) || HasControlOrWhitespace(endpoint.basePath) ||
        HasControlChars(endpoint.apiKey) || HasControlOrWhitespace(method) || HasControlOrWhitespace(pathAndQuery)) {
        resp.error = "Invalid HTTP endpoint or request parameter";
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
    if (!SendAll(sock, reqStr, timeoutMs - elapsedSend, resp.error)) {
        CloseSock(sock);
        return resp;
    }

    constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdrEnd = std::string::npos;
    int64_t contentLength = -1;
    bool chunked = false;
    bool headersParsed = false;
    bool completeBody = false;

    while (true) {
        const auto elapsed = static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
        const int rem = timeoutMs - elapsed;
        if (rem <= 0 || !WaitSockEvent(sock, false, rem)) {
            if (resp.error.empty()) resp.error = "HTTP response timeout";
            break;
        }
#ifdef _WIN32
        const int nr = ::recv(sock, buf, sizeof(buf), 0);
#else
        const ssize_t nr = ::recv(sock, buf, sizeof(buf), 0);
#endif
        auto failRead = [&](std::string msg) {
            resp.status = 0;
            resp.body.clear();
            resp.error = std::move(msg);
            CloseSock(sock);
            return resp;
        };
        if (nr > 0) {
            if (raw.size() + static_cast<size_t>(nr) > kMaxHeaderBytes + kMaxTuiHttpBodyBytes + 65536u) {
                return failRead("HTTP response exceeds maximum allowed size");
            }
            raw.append(buf, static_cast<size_t>(nr));
            if (!headersParsed) {
                const size_t sep = raw.find("\r\n\r\n");
                if (sep != std::string::npos) {
                    if (sep > kMaxHeaderBytes) {
                        return failRead("HTTP headers too large");
                    }
                    headersParsed = true;
                    hdrEnd = sep + 4;
                    if (!ParseHttpResponseHeaders(std::string_view(raw).substr(0, sep),
                                                  resp.status, contentLength, chunked, resp.error)) {
                        resp.status = 0;
                        resp.body.clear();
                        CloseSock(sock);
                        return resp;
                    }
                } else if (raw.size() > kMaxHeaderBytes) {
                    return failRead("HTTP headers too large");
                }
            }
            if (headersParsed) {
                const std::string_view bodyView = std::string_view(raw).substr(hdrEnd);
                if (chunked) {
                    if (!TryDecodeChunked(bodyView, nullptr, completeBody)) {
                        return failRead("Malformed chunked HTTP body");
                    }
                    if (completeBody) break;
                } else if (contentLength >= 0 && bodyView.size() >= static_cast<size_t>(contentLength)) {
                    completeBody = true;
                    break;
                }
            }
        } else if (nr == 0) {
            if (headersParsed && !chunked && contentLength < 0) {
                completeBody = true;
            }
            break;
        } else {
            const int err = LastSockError();
#ifdef _WIN32
            if (err == WSAEWOULDBLOCK) continue;
#else
            if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK) continue;
#endif
            if (resp.error.empty()) resp.error = "HTTP read failed";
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
        bool done = false;
        if (!TryDecodeChunked(bodyView, &resp.body, done) || !done) {
            if (resp.error.empty()) resp.error = "Malformed or truncated chunked HTTP body";
            resp.body.clear();
            resp.status = 0;
        }
    } else if (contentLength >= 0) {
        if (bodyView.size() < static_cast<size_t>(contentLength)) {
            if (resp.error.empty()) resp.error = "Truncated HTTP response";
            resp.body.clear();
            resp.status = 0;
        } else {
            resp.body.assign(bodyView.substr(0, static_cast<size_t>(contentLength)));
        }
    } else if (!completeBody) {
        if (resp.error.empty()) resp.error = "Incomplete HTTP response";
        resp.body.clear();
        resp.status = 0;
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
    lastUptimeS_ = -1;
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

    if (lastUptimeS_ >= 0 && snap.uptimeS < lastUptimeS_) {
        // Target server uptime regressed (restarted): clear stale log ring & re-baseline.
        snap.logs.clear();
        snap.speculativeLabel.clear();
        ResetSession();
    }
    lastUptimeS_ = snap.uptimeS;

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
                    // Fallback: sequence numbers regressed within same uptime second.
                    snap.logs.clear();
                    snap.speculativeLabel.clear();
                    latestSeq_ = 0;
                    hasLogsBaseline_ = false;
                    detectedDFlash2_ = false;
                    const TuiHttpResponse retryResp = TuiHttpRequest(endpoint_, "GET", "/api/logs?limit=200", {}, timeoutMs);
                    if (retryResp.status == 200 && ParseHttpJson(retryResp.body, logRoot, logErr)) {
                        ParseLogsJson(logRoot, delta, &nextSeq);
                    }
                }
                if (!hasLogsBaseline_) {
                    snap.logs.clear();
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

bool TuiServerPoller::PostRuntimeYield(int level,
                                       std::string_view reason,
                                       bool autoResume,
                                       std::string& noticeOut,
                                       int timeoutMs) {
    Json::Value req(Json::objectValue);
    req["level"] = (level == 1) ? "kv_only" : "full_vram_yield";
    if (!reason.empty()) req["reason"] = std::string(reason);
    req["auto_resume"] = autoResume;
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/runtime/yield", SerializeCompactJson(req), timeoutMs);
    if (resp.status != 200) {
        noticeOut = "VRAM yield failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    Json::Value root;
    std::string parseErr;
    if (ParseHttpJson(resp.body, root, parseErr) && root.isMember("runtime") && root["runtime"].isObject()) {
        const auto& rt = root["runtime"];
        const double reclaimedMb = static_cast<double>(rt.get("vram_reclaimed_bytes", Json::UInt64(0)).asUInt64()) / (1024.0 * 1024.0);
        const uint64_t preserved = rt.get("preserved_sessions", Json::UInt64(0)).asUInt64();
        noticeOut = std::string("Yielded (L") + std::to_string(level) + "): -"
            + std::to_string(static_cast<uint64_t>(reclaimedMb + 0.5)) + " MiB, " + std::to_string(preserved) + " sess saved";
        return true;
    }
    noticeOut = "Runtime yielded (L" + std::to_string(level) + ")";
    return true;
}

bool TuiServerPoller::PostRuntimeResume(std::string_view leaseId, std::string& noticeOut, int timeoutMs) {
    Json::Value req(Json::objectValue);
    if (!leaseId.empty()) req["lease_id"] = std::string(leaseId);
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/runtime/resume", SerializeCompactJson(req), timeoutMs);
    if (resp.status != 200) {
        noticeOut = "Runtime resume failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    noticeOut = "Runtime resumed";
    return true;
}

bool TuiServerPoller::PostCacheFlush(std::string& noticeOut, int timeoutMs) {
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/cache/flush", "{}", timeoutMs);
    if (resp.status != 200) {
        noticeOut = "Cache flush failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    Json::Value root;
    std::string parseErr;
    if (ParseHttpJson(resp.body, root, parseErr)) {
        const uint64_t cnt = root.get("scheduled_count", Json::UInt64(0)).asUInt64();
        noticeOut = "Flushed " + std::to_string(cnt) + " state entry(s) to disk";
        return true;
    }
    noticeOut = "State cache flushed to disk";
    return true;
}

bool TuiServerPoller::PostCachePin(uint64_t entryId, bool pinned, std::string& noticeOut, int timeoutMs) {
    Json::Value req(Json::objectValue);
    req["id"] = Json::UInt64(entryId);
    req["pinned"] = pinned;
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/cache/pin", SerializeCompactJson(req), timeoutMs);
    if (resp.status != 200) {
        noticeOut = "Cache pin failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    noticeOut = "Entry #" + std::to_string(entryId) + (pinned ? " pinned" : " unpinned");
    return true;
}

bool TuiServerPoller::PostCacheEvict(uint64_t entryId, bool includePinned, std::string& noticeOut, int timeoutMs) {
    Json::Value req(Json::objectValue);
    req["id"] = Json::UInt64(entryId);
    req["include_pinned"] = includePinned;
    const TuiHttpResponse resp = TuiHttpRequest(endpoint_, "POST", "/api/cache/evict", SerializeCompactJson(req), timeoutMs);
    if (resp.status != 200) {
        noticeOut = "Cache evict failed: " + ExtractApiErrorMessage(resp);
        return false;
    }
    noticeOut = "Evicted cache entry #" + std::to_string(entryId);
    return true;
}

} // namespace aila::server::tui
