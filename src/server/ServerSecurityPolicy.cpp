#include "server/ServerConfig.hpp"
#include "server/ServerJson.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>

namespace aila::server {

bool IsValidCorsOrigin(std::string_view value) noexcept {
    if (value.empty() || value.size() > 512 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        if (ch <= 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool IsCorsEnabled(std::string_view corsOrigin) noexcept {
    if (corsOrigin.empty()) return false;
    auto eqInsensitive = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            const unsigned char ca = static_cast<unsigned char>(a[i]);
            const unsigned char cb = static_cast<unsigned char>(b[i]);
            const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
            const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
            if (la != lb) return false;
        }
        return true;
    };
    return !eqInsensitive(corsOrigin, "none") && !eqInsensitive(corsOrigin, "off");
}

bool IsValidApiKey(std::string_view value) noexcept {
    if (value.size() > 512 || !ValidUtf8(value)) return false;
    for (const unsigned char ch : value) {
        if (ch < 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool ConstantTimeEqual(std::string_view a, std::string_view b) noexcept {
    volatile unsigned char diff = (a.size() == b.size()) ? 0 : 1;
    const size_t maxLen = (std::max)(a.size(), b.size());
    for (size_t i = 0; i < maxLen; ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
        diff = static_cast<unsigned char>(diff | (ca ^ cb));
    }
    return diff == 0;
}

std::optional<std::string_view> ExtractBearerToken(std::string_view authHeader) noexcept {
    while (!authHeader.empty() && (authHeader.front() == ' ' || authHeader.front() == '\t')) {
        authHeader.remove_prefix(1);
    }
    while (!authHeader.empty() && (authHeader.back() == ' ' || authHeader.back() == '\t')) {
        authHeader.remove_suffix(1);
    }
    constexpr std::string_view kPrefix = "bearer";
    if (authHeader.size() <= kPrefix.size()) return std::nullopt;
    for (size_t i = 0; i < kPrefix.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(authHeader[i]);
        const unsigned char lower = (ch >= 'A' && ch <= 'Z') ? static_cast<unsigned char>(ch + ('a' - 'A')) : ch;
        if (lower != static_cast<unsigned char>(kPrefix[i])) return std::nullopt;
    }
    if (authHeader[kPrefix.size()] != ' ' && authHeader[kPrefix.size()] != '\t') return std::nullopt;
    authHeader.remove_prefix(kPrefix.size());
    while (!authHeader.empty() && (authHeader.front() == ' ' || authHeader.front() == '\t')) {
        authHeader.remove_prefix(1);
    }
    if (authHeader.empty()) return std::nullopt;
    return authHeader;
}

bool IsAuthorizedBearerHeader(std::string_view authHeader, std::string_view expectedApiKey) noexcept {
    if (expectedApiKey.empty()) return true;
    const auto token = ExtractBearerToken(authHeader);
    if (!token) return false;
    return ConstantTimeEqual(*token, expectedApiKey);
}

bool IsAuthorizedRequest(std::string_view authHeader, std::string_view xApiKeyHeader, std::string_view expectedApiKey) noexcept {
    if (expectedApiKey.empty()) return true;
    // If Authorization header is present, validate it strictly so a wrong Bearer token
    // is never silently overridden by another header.
    if (!authHeader.empty()) {
        return IsAuthorizedBearerHeader(authHeader, expectedApiKey);
    }
    if (!xApiKeyHeader.empty()) {
        size_t begin = 0;
        size_t end = xApiKeyHeader.size();
        while (begin < end && (xApiKeyHeader[begin] == ' ' || xApiKeyHeader[begin] == '	')) ++begin;
        while (end > begin && (xApiKeyHeader[end - 1] == ' ' || xApiKeyHeader[end - 1] == '	')) --end;
        const std::string_view key = xApiKeyHeader.substr(begin, end - begin);
        if (!key.empty()) return ConstantTimeEqual(key, expectedApiKey);
    }
    return false;
}

bool IsStateChangingApiPath(std::string_view path) noexcept {
    return path == "/api/config" || path == "/api/restart" || path == "/api/cache/lock" ||
           path == "/api/cache/entries" || path == "/api/cache/pin" || path == "/api/cache/evict" ||
           path == "/api/cache/flush" || path == "/api/runtime/yield" || path == "/api/runtime/resume" ||
           path == "/api/runtime/prefetch";
}

bool RequiresHostHeaderValidation(std::string_view path) noexcept {
    // /healthz is a minimal unauthenticated liveness probe exposing only
    // status/initializing/auth_required; every other matched endpoint requires
    // Host header validation to prevent DNS rebinding.
    return path != "/healthz";
}

namespace {

std::string_view TrimOws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

bool AsciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(b[i]);
        const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + ('a' - 'A')) : ca;
        const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + ('a' - 'A')) : cb;
        if (la != lb) return false;
    }
    return true;
}

std::string_view UnwrapIpv6Brackets(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        return host.substr(1, host.size() - 2);
    }
    return host;
}

bool IsLoopbackHost(std::string_view host) noexcept {
    const std::string_view bare = UnwrapIpv6Brackets(host);
    return bare == "127.0.0.1" || bare == "::1" || AsciiEqualsIgnoreCase(bare, "localhost");
}

bool IsWildcardBindHost(std::string_view host) noexcept {
    const std::string_view bare = UnwrapIpv6Brackets(host);
    return bare == "0.0.0.0" || bare == "::";
}

struct ParsedAuthority {
    std::string_view host; // unwrapped IPv6 or hostname/IPv4
    uint16_t port = 0;
};

bool ParseHostAndPort(std::string_view authority, uint16_t defaultPort, ParsedAuthority& out) noexcept {
    authority = TrimOws(authority);
    if (authority.empty() || authority.size() > 512) return false;
    for (const unsigned char ch : authority) {
        if (ch <= 0x20 || ch == 0x7f || ch == '/' || ch == '?' || ch == '#' || ch == '@' || ch == '\\') {
            return false;
        }
    }

    std::string_view hostPart;
    std::string_view portPart;
    if (authority.front() == '[') {
        const size_t close = authority.find(']');
        if (close == std::string_view::npos || close == 1) return false;
        hostPart = authority.substr(1, close - 1);
        const std::string_view rest = authority.substr(close + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || rest.size() == 1) return false;
            portPart = rest.substr(1);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos && authority.find(':') == colon) {
            hostPart = authority.substr(0, colon);
            portPart = authority.substr(colon + 1);
            if (portPart.empty()) return false;
        } else if (colon != std::string_view::npos) {
            // Unbracketed IPv6 in Host/Origin header is invalid per RFC 3986.
            return false;
        } else {
            hostPart = authority;
        }
    }

    if (hostPart.empty()) return false;
    uint16_t parsedPort = defaultPort;
    if (!portPart.empty()) {
        uint32_t acc = 0;
        for (const char ch : portPart) {
            if (ch < '0' || ch > '9') return false;
            acc = acc * 10u + static_cast<uint32_t>(ch - '0');
            if (acc > 65535u) return false;
        }
        if (acc == 0u) return false;
        parsedPort = static_cast<uint16_t>(acc);
    }

    out.host = hostPart;
    out.port = parsedPort;
    return true;
}

bool ParseOriginUrl(std::string_view origin, std::string_view& schemeOut, ParsedAuthority& authOut) noexcept {
    origin = TrimOws(origin);
    if (origin.empty() || AsciiEqualsIgnoreCase(origin, "null")) return false;
    const size_t sep = origin.find("://");
    if (sep == std::string_view::npos || sep == 0) return false;
    const std::string_view scheme = origin.substr(0, sep);
    uint16_t defaultPort = 0;
    if (AsciiEqualsIgnoreCase(scheme, "http")) {
        defaultPort = 80;
    } else if (AsciiEqualsIgnoreCase(scheme, "https")) {
        defaultPort = 443;
    } else {
        return false;
    }
    const std::string_view authority = origin.substr(sep + 3);
    if (!ParseHostAndPort(authority, defaultPort, authOut)) {
        return false;
    }
    schemeOut = scheme;
    return true;
}

bool HostMatchesBoundHost(std::string_view requestHost, std::string_view boundHost) noexcept {
    const std::string_view bareBound = UnwrapIpv6Brackets(boundHost);
    if (bareBound.empty()) return false;
    if (IsWildcardBindHost(bareBound)) {
        return true;
    }
    if (AsciiEqualsIgnoreCase(requestHost, bareBound)) {
        return true;
    }
    if (IsLoopbackHost(bareBound) && IsLoopbackHost(requestHost)) {
        return true;
    }
    return false;
}

} // namespace

bool IsAllowedHostHeader(std::string_view hostHeader,
                         std::string_view boundHost,
                         uint16_t boundPort) noexcept {
    ParsedAuthority parsed;
    if (!ParseHostAndPort(hostHeader, 80, parsed)) {
        return false;
    }
    if (parsed.port != boundPort) {
        return false;
    }
    return HostMatchesBoundHost(parsed.host, boundHost);
}

bool IsHostHeaderAllowedForPath(std::string_view path,
                                std::string_view hostHeader,
                                std::string_view boundHost,
                                uint16_t boundPort) noexcept {
    if (!RequiresHostHeaderValidation(path)) {
        return true;
    }
    return IsAllowedHostHeader(hostHeader, boundHost, boundPort);
}

bool IsAllowedOriginHeader(std::string_view originHeader,
                           std::string_view boundHost,
                           uint16_t boundPort,
                           std::string_view corsOrigin,
                           bool isAdminEndpoint,
                           std::string_view hostHeader) noexcept {
    std::string_view reqScheme;
    ParsedAuthority reqAuth;
    if (!ParseOriginUrl(originHeader, reqScheme, reqAuth)) {
        return false;
    }
    // Same-origin match against the plaintext HTTP/1.1 bound listener.
    if (AsciiEqualsIgnoreCase(reqScheme, "http") && reqAuth.port == boundPort) {
        if (IsWildcardBindHost(boundHost)) {
            ParsedAuthority hostAuth;
            if (ParseHostAndPort(hostHeader, 80, hostAuth) &&
                hostAuth.port == boundPort &&
                (AsciiEqualsIgnoreCase(reqAuth.host, hostAuth.host) ||
                 (IsLoopbackHost(hostAuth.host) && IsLoopbackHost(reqAuth.host)))) {
                return true;
            }
        } else if (HostMatchesBoundHost(reqAuth.host, boundHost)) {
            return true;
        }
    }
    // Configured explicit CORS allowlist match.
    if (IsCorsEnabled(corsOrigin)) {
        if (corsOrigin == "*") {
            return !isAdminEndpoint;
        }
        std::string_view cfgScheme;
        ParsedAuthority cfgAuth;
        if (ParseOriginUrl(corsOrigin, cfgScheme, cfgAuth)) {
            if (AsciiEqualsIgnoreCase(reqScheme, cfgScheme) &&
                reqAuth.port == cfgAuth.port &&
                AsciiEqualsIgnoreCase(reqAuth.host, cfgAuth.host)) {
                return true;
            }
        }
    }
    return false;
}

bool ShouldAttachCorsHeaders(std::string_view path,
                             std::string_view corsOrigin,
                             std::string_view requestOrigin,
                             std::string_view boundHost,
                             uint16_t boundPort,
                             std::string_view hostHeader) noexcept {
    if (!IsCorsEnabled(corsOrigin)) {
        return false;
    }
    const bool isAdminPath = IsStateChangingApiPath(path) ||
        (path.size() >= 5 && path.substr(0, 5) == "/api/");
    if (corsOrigin == "*" && isAdminPath) {
        return false;
    }
    const std::string_view trimmedOrigin = TrimOws(requestOrigin);
    if (!trimmedOrigin.empty()) {
        return IsAllowedOriginHeader(trimmedOrigin, boundHost, boundPort, corsOrigin, isAdminPath, hostHeader);
    }
    return true;
}

} // namespace aila::server
