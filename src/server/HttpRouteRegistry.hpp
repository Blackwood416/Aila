#pragma once

#include "server/HttpServer.hpp"
#include "server/RequestRunner.hpp"

#include <drogon/HttpAppFramework.h>

#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace aila::server {

struct WebUiAssetView {
    std::string_view contentType;
    std::string_view body;
    std::string_view etag;
};

struct WebUiAssetProvider {
    std::function<bool(std::string_view)> isWebUiPath;
    std::vector<std::string_view> routes;
    std::function<std::optional<WebUiAssetView>(std::string_view)> lookup;
};

class HttpRouteRegistry final {
public:
    static void RegisterRoutes(drogon::HttpAppFramework& app,
                               std::shared_ptr<RequestRunner> runner,
                               const ServerOptions& options,
                               std::atomic<bool>& stopRequested,
                               WebUiAssetProvider webUi);
};

} // namespace aila::server
