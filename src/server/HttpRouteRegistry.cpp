#include "server/HttpRouteRegistry.hpp"

#include "server/HttpMediaParsers.hpp"
#include "server/HttpServerHelpers.hpp"
#include "server/MediaJobTracker.hpp"
#include "server/ServerLog.hpp"

#include <drogon/utils/Utilities.h>
#include <simdjson.h>

#include <charconv>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace aila::server {
namespace {

using Clock = std::chrono::steady_clock;
using namespace aila::server::detail;

} // namespace

void HttpRouteRegistry::RegisterRoutes(drogon::HttpAppFramework& app,
                                       std::shared_ptr<RequestRunner> runner,
                                       const ServerOptions& options,
                                       std::atomic<bool>& stopRequested,
                                       WebUiAssetProvider webUi) {
    auto sharedWebUi = std::make_shared<WebUiAssetProvider>(std::move(webUi));
    auto isWebUiPath = [sharedWebUi](std::string_view path) noexcept -> bool {
        if (path == "/favicon.ico") return true;
        return sharedWebUi && sharedWebUi->isWebUiPath && sharedWebUi->isWebUiPath(path);
    };

    app.registerPreRoutingAdvice([runner, isWebUiPath](const drogon::HttpRequestPtr& request,
        drogon::AdviceCallback&& reply, drogon::AdviceChainCallback&& next) {
        auto conn = request->getConnectionPtr().lock();
        if (!conn || !runner->ClaimConnection(conn)) return;
        if (runner->IsStopping()) {
            reply(JsonResponse(ApiError(503, "server_stopping", "Server is stopping").ToJson(), 503));
            return;
        }
        if (request->version() != drogon::Version::kHttp11 || !request->getHeader("upgrade").empty()) {
            reply(JsonResponse(ApiError(400, "unsupported_protocol", "Use plaintext HTTP/1.1 without Upgrade").ToJson(), 400));
            return;
        }
        const auto configSnap = runner->SnapshotConfig();
        const auto& opts = configSnap->options;
        const auto& path = request->path();
        if (request->method() == drogon::Options) {
            const std::string origin = request->getHeader("origin");
            const std::string hostHeader = request->getHeader("host");
            const bool isAdminPath = IsStateChangingApiPath(path) ||
                (path.size() >= 5 && path.substr(0, 5) == "/api/");
            if (!origin.empty() &&
                !IsAllowedOriginHeader(origin, opts.host, opts.port, opts.corsOrigin, isAdminPath, hostHeader)) {
                reply(JsonResponse(ApiError(403, "forbidden_origin", "Cross-origin preflight denied").ToJson(), 403));
                return;
            }
            auto response = drogon::HttpResponse::newHttpResponse();
            response->setStatusCode(drogon::k204NoContent);
            response->addHeader("Cache-Control", "no-store");
            reply(response);
            return;
        }
        const bool allowWebUiAsset = opts.enableWebUi && isWebUiPath(path);
        const bool allowWebUiApi = opts.enableWebUi &&
            (path == "/api/config" || path == "/api/logs" || path == "/api/restart" || path == "/api/telemetry" ||
             path == "/api/cache/lock");
        const bool allowRuntimeAndCacheApi =
            path == "/api/runtime/status" || path == "/api/runtime/yield" || path == "/api/runtime/resume" || path == "/api/runtime/prefetch" ||
            path == "/api/cache/status" || path == "/api/cache/entries" || path == "/api/cache/flush" ||
            path == "/api/cache/pin" || path == "/api/cache/evict";
        const bool allowMediaPath =
            path == "/v1/audio/transcriptions" || path == "/v1/audio/alignments" ||
            path == "/v1/audio/speech" || path == "/v1/vision/detections";
        if (path != "/health" && path != "/healthz" && path != "/v1/models" &&
            path != "/v1/chat/completions" && path != "/v1/completions" &&
            !allowMediaPath && !allowWebUiAsset && !allowWebUiApi && !allowRuntimeAndCacheApi) {
            reply(JsonResponse(ApiError(404, "not_found", "Unknown endpoint").ToJson(), 404));
            return;
        }
        const std::string hostHeader = request->getHeader("host");
        if (!IsHostHeaderAllowedForPath(path, hostHeader, opts.host, opts.port)) {
            reply(JsonResponse(ApiError(403, "invalid_host", "Host header does not match server listener").ToJson(), 403));
            return;
        }
        if ((request->method() == drogon::Post || request->method() == drogon::Delete) && IsStateChangingApiPath(path)) {
            const std::string originHeader = request->getHeader("origin");
            bool originExplicitlyAllowed = false;
            if (!originHeader.empty()) {
                if (!IsAllowedOriginHeader(originHeader, opts.host, opts.port, opts.corsOrigin, true, hostHeader)) {
                    reply(JsonResponse(ApiError(403, "forbidden_origin", "Origin header is not allowed for administrative API").ToJson(), 403));
                    return;
                }
                originExplicitlyAllowed = true;
            }
            const std::string fetchSite = request->getHeader("sec-fetch-site");
            if (!originExplicitlyAllowed && fetchSite == "cross-site") {
                reply(JsonResponse(ApiError(403, "forbidden_origin", "Cross-site administrative request denied").ToJson(), 403));
                return;
            }
        }
        if (!opts.apiKey.empty()) {
            const bool isPublicPath = (path == "/healthz") || allowWebUiAsset;
            if (!isPublicPath) {
                const std::string authHeader = request->getHeader("authorization");
                const std::string xApiKeyHeader = request->getHeader("x-api-key");
                if (!IsAuthorizedRequest(authHeader, xApiKeyHeader, opts.apiKey)) {
                    auto response = JsonResponse(
                        ApiError(401, "invalid_api_key", "Invalid or missing API key").ToJson(), 401);
                    response->addHeader("WWW-Authenticate", "Bearer realm=\"AilaServer\"");
                    reply(response);
                    return;
                }
            }
        }
        next();
    });

    app.registerPreSendingAdvice([runner](const drogon::HttpRequestPtr& request, const drogon::HttpResponsePtr& response) {
        response->setCloseConnection(!response->asyncStreamCallback());
        response->addHeader("Connection", "close");
        const auto configSnap = runner->SnapshotConfig();
        const auto& opts = configSnap->options;
        const std::string path = request ? request->path() : std::string{};
        const std::string reqOrigin = request ? request->getHeader("origin") : std::string{};
        const std::string reqHost = request ? request->getHeader("host") : std::string{};
        if (ShouldAttachCorsHeaders(path, opts.corsOrigin, reqOrigin, opts.host, opts.port, reqHost)) {
            response->addHeader("Access-Control-Allow-Origin", opts.corsOrigin);
            if (opts.corsOrigin != "*") {
                const std::string existingVary = response->getHeader("vary");
                if (existingVary.empty()) {
                    response->addHeader("Vary", "Origin");
                } else if (existingVary.find("Origin") == std::string::npos) {
                    response->addHeader("Vary", existingVary + ", Origin");
                }
            }
            response->addHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
            response->addHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key, X-Requested-With");
            response->addHeader("Access-Control-Max-Age", "86400");
        }
    });

    app.registerHandler("/health", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        auto report = runner->Report();
        const std::string healthState = report["status"].asString();
        const int status = (healthState == "ok" || healthState == "degraded" || healthState == "suspended") ? 200 : 503;
        if (status >= 400) {
            if (report["initializing"].asBool()) {
                DefaultServerLog().Debug("http", "GET /health status=503 (initializing: " + report["init_stage"].asString() + ")");
            } else {
                DefaultServerLog().Warn("http", "GET /health status=" + std::to_string(status));
            }
        } else {
            DefaultServerLog().Verbose("http", "GET /health status=200");
        }
        reply(JsonResponse(JsonText(report), status));
    }, {drogon::Get});

    app.registerHandler("/healthz", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        auto report = runner->Report();
        const std::string healthState = report["status"].asString();
        const int status = (healthState == "ok" || healthState == "degraded" || healthState == "suspended") ? 200 : 503;
        Json::Value out(Json::objectValue);
        out["status"] = healthState;
        out["initializing"] = report["initializing"].asBool();
        const auto configSnap = runner->SnapshotConfig();
        out["auth_required"] = !configSnap->options.apiKey.empty();
        reply(JsonResponse(JsonText(out), status));
    }, {drogon::Get});

    app.registerHandler("/v1/models", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        if (!runner->IsReady()) {
            reply(JsonResponse(ApiError(503, "server_initializing", "Models are still loading; please wait").ToJson(), 503));
            return;
        }
        reply(JsonResponse(JsonText(runner->BuildModelsJson())));
    }, {drogon::Get});

    app.registerHandler("/v1/chat/completions", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try { runner->Handle(request, reply, false); }
        catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/chat/completions status=" + std::to_string(error.httpStatus) +
                " code=" + error.code + (error.param.empty() ? std::string{} : (" param=" + error.param)) +
                " msg=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        }
        catch (const std::exception& e) {
            DefaultServerLog().Error("http", std::string("dispatch_failed POST /v1/chat/completions: ") + e.what());
            reply(JsonResponse(ApiError(500, "request_dispatch_failed", "Could not dispatch the request").ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/completions", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try { runner->Handle(request, reply, true); }
        catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/completions status=" + std::to_string(error.httpStatus) +
                " code=" + error.code + (error.param.empty() ? std::string{} : (" param=" + error.param)) +
                " msg=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        }
        catch (const std::exception& e) {
            DefaultServerLog().Error("http", std::string("dispatch_failed POST /v1/completions: ") + e.what());
            reply(JsonResponse(ApiError(500, "request_dispatch_failed", "Could not dispatch the request").ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/transcriptions", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            runner->CheckMediaAdmissionOrThrow();
            auto asr = runner->AsrWorker();
            if (!asr && !runner->HasPlannedMediaModality(MediaKind::Asr)) {
                throw ApiError(503, "model_not_loaded", "No ASR model is loaded (--asr-model)");
            }
            auto parsed = std::make_shared<ParsedAsrHttp>(ParseAsrHttpRequest(request));
            const size_t audioBytesCount = parsed->audioBytes.size();
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            const auto jobId = runner->MediaJobs().Reserve(MediaKind::Asr, "/v1/audio/transcriptions");
            if (!runner->PostMediaJob([runner, asr, parsed, sharedReply, audioBytesCount, jobId]() mutable {
                if (runner->MediaJobs().IsCancelRequested(jobId)) {
                    runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                    (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                    return;
                }
                runner->MediaJobs().MarkRunning(jobId);
                if (!asr) {
                    const auto ensure = runner->EnsureRuntimeActiveForRequest(std::chrono::seconds(120));
                    if (ensure.outcome != EnsureActiveOutcome::Ready) {
                        runner->MediaJobs().MarkFailed(jobId, "runtime_suspended");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspended", ensure.detail.empty() ? "Runtime unavailable" : ensure.detail).ToJson(), 503));
                        return;
                    }
                    if (runner->MediaJobs().IsCancelRequested(jobId)) {
                        runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                        return;
                    }
                    asr = runner->AsrWorker();
                    if (!asr) {
                        runner->MediaJobs().MarkFailed(jobId, "model_not_loaded");
                        (*sharedReply)(JsonResponse(ApiError(503, "model_not_loaded", "No ASR model is loaded (--asr-model)").ToJson(), 503));
                        return;
                    }
                }
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/transcriptions bytes=" + std::to_string(audioBytesCount) +
                    " ext=" + parsed->filenameExt + " format=" + parsed->responseFormat);
                try {
                    const auto res = asr->Transcribe(
                        parsed->audioBytes, parsed->filenameExt, parsed->language,
                        parsed->prompt, parsed->segmentSec, parsed->pastTextConditioning, parsed->temperature);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/transcriptions status=200 language=" + res.language +
                        " text_bytes=" + std::to_string(res.text.size()) +
                        " duration_ms=" + std::to_string(ms));
                    runner->MediaJobs().MarkCompleted(jobId);
                    if (parsed->responseFormat == "text") {
                        auto resp = drogon::HttpResponse::newHttpResponse();
                        resp->setStatusCode(drogon::k200OK);
                        resp->setContentTypeString("text/plain; charset=utf-8");
                        resp->addHeader("Cache-Control", "no-store");
                        resp->setBody(res.text);
                        (*sharedReply)(resp);
                    } else {
                        Json::Value out(Json::objectValue);
                        out["text"] = res.text;
                        out["language"] = res.language;
                        out["duration_ms"] = Json::Int64(ms);
                        (*sharedReply)(JsonResponse(JsonText(out), 200));
                    }
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    runner->MediaJobs().MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/transcriptions status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    runner->MediaJobs().MarkFailed(jobId, "asr_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/transcriptions: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "asr_failed", err.what()).ToJson(), 500));
                }
            })) {
                runner->MediaJobs().MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/transcriptions status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "asr_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/alignments", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            runner->CheckMediaAdmissionOrThrow();
            auto align = runner->AlignWorker();
            if (!align && !runner->HasPlannedMediaModality(MediaKind::Align)) {
                throw ApiError(503, "model_not_loaded", "No ForcedAligner model is loaded (--align-model)");
            }
            auto parsed = std::make_shared<ParsedAlignHttp>(ParseAlignHttpRequest(request));
            const size_t audioBytesCount = parsed->audioBytes.size();
            const size_t textLen = parsed->text.size();
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            const auto jobId = runner->MediaJobs().Reserve(MediaKind::Align, "/v1/audio/alignments");
            if (!runner->PostMediaJob([runner, align, parsed, sharedReply, audioBytesCount, textLen, jobId]() mutable {
                if (runner->MediaJobs().IsCancelRequested(jobId)) {
                    runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                    (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                    return;
                }
                runner->MediaJobs().MarkRunning(jobId);
                if (!align) {
                    const auto ensure = runner->EnsureRuntimeActiveForRequest(std::chrono::seconds(120));
                    if (ensure.outcome != EnsureActiveOutcome::Ready) {
                        runner->MediaJobs().MarkFailed(jobId, "runtime_suspended");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspended", ensure.detail.empty() ? "Runtime unavailable" : ensure.detail).ToJson(), 503));
                        return;
                    }
                    if (runner->MediaJobs().IsCancelRequested(jobId)) {
                        runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                        return;
                    }
                    align = runner->AlignWorker();
                    if (!align) {
                        runner->MediaJobs().MarkFailed(jobId, "model_not_loaded");
                        (*sharedReply)(JsonResponse(ApiError(503, "model_not_loaded", "No ForcedAligner model is loaded (--align-model)").ToJson(), 503));
                        return;
                    }
                }
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/alignments bytes=" + std::to_string(audioBytesCount) +
                    " ext=" + parsed->filenameExt + " chars=" + std::to_string(textLen) +
                    " language=" + parsed->language);
                try {
                    const auto res = align->Align(
                        parsed->audioBytes, parsed->filenameExt, parsed->text, parsed->language);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/alignments status=200 count=" + std::to_string(res.items.size()) +
                        " duration_ms=" + std::to_string(ms));
                    Json::Value out(Json::objectValue);
                    out["object"] = "audio.alignment";
                    out["model"] = runner->MediaModelId("align");
                    out["text"] = res.text;
                    out["language"] = res.language;
                    out["count"] = Json::UInt64(res.items.size());
                    out["duration_ms"] = Json::Int64(ms);
                    Json::Value arr(Json::arrayValue);
                    for (const auto& it : res.items) {
                        Json::Value item(Json::objectValue);
                        item["text"] = it.text;
                        item["start_ms"] = it.startMs;
                        item["end_ms"] = it.endMs;
                        arr.append(std::move(item));
                    }
                    out["items"] = std::move(arr);
                    runner->MediaJobs().MarkCompleted(jobId);
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    runner->MediaJobs().MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/alignments status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    runner->MediaJobs().MarkFailed(jobId, "align_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/alignments: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "align_failed", err.what()).ToJson(), 500));
                }
            })) {
                runner->MediaJobs().MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/alignments status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "align_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/audio/speech", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            runner->CheckMediaAdmissionOrThrow();
            auto tts = runner->TtsWorker();
            if (!tts && !runner->HasPlannedMediaModality(MediaKind::Tts)) {
                throw ApiError(503, "model_not_loaded", "No TTS model is loaded (--tts-model)");
            }
            auto params = std::make_shared<TtsRequestParams>(ParseTtsHttpRequest(request));
            const size_t textLen = params->text.size();
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            const auto jobId = runner->MediaJobs().Reserve(MediaKind::Tts, "/v1/audio/speech");
            if (!runner->PostMediaJob([runner, tts, params, sharedReply, textLen, jobId]() mutable {
                if (runner->MediaJobs().IsCancelRequested(jobId)) {
                    runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                    (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                    return;
                }
                runner->MediaJobs().MarkRunning(jobId);
                if (!tts) {
                    const auto ensure = runner->EnsureRuntimeActiveForRequest(std::chrono::seconds(120));
                    if (ensure.outcome != EnsureActiveOutcome::Ready) {
                        runner->MediaJobs().MarkFailed(jobId, "runtime_suspended");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspended", ensure.detail.empty() ? "Runtime unavailable" : ensure.detail).ToJson(), 503));
                        return;
                    }
                    if (runner->MediaJobs().IsCancelRequested(jobId)) {
                        runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                        return;
                    }
                    tts = runner->TtsWorker();
                    if (!tts) {
                        runner->MediaJobs().MarkFailed(jobId, "model_not_loaded");
                        (*sharedReply)(JsonResponse(ApiError(503, "model_not_loaded", "No TTS model is loaded (--tts-model)").ToJson(), 503));
                        return;
                    }
                }
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/audio/speech chars=" + std::to_string(textLen) +
                    " format=" + params->format +
                    (params->voice.empty() ? "" : " speaker=" + params->voice));
                try {
                    auto res = tts->Synthesize(*params);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/audio/speech status=200 bytes=" + std::to_string(res.audioBytes.size()) +
                        " duration_ms=" + std::to_string(ms));
                    auto resp = drogon::HttpResponse::newHttpResponse();
                    resp->setStatusCode(drogon::k200OK);
                    resp->setContentTypeString(params->format == "pcm" ? "application/octet-stream" : "audio/wav");
                    resp->addHeader("Cache-Control", "no-store");
                    resp->setBody(std::move(res.audioBytes));
                    runner->MediaJobs().MarkCompleted(jobId);
                    (*sharedReply)(resp);
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    runner->MediaJobs().MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/audio/speech status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    runner->MediaJobs().MarkFailed(jobId, "tts_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/audio/speech: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "tts_failed", err.what()).ToJson(), 500));
                }
            })) {
                runner->MediaJobs().MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/audio/speech status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "tts_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/v1/vision/detections", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            runner->CheckMediaAdmissionOrThrow();
            auto yolo = runner->YoloWorker();
            if (!yolo && !runner->HasPlannedMediaModality(MediaKind::Vision)) {
                throw ApiError(503, "model_not_loaded", "No YOLO vision model is loaded (--yolo-model)");
            }
            auto parsed = std::make_shared<ParsedVisionHttp>(ParseVisionHttpRequest(request));
            const size_t imgBytes = parsed->imageBytes.size();
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            const auto jobId = runner->MediaJobs().Reserve(MediaKind::Vision, "/v1/vision/detections");
            if (!runner->PostMediaJob([runner, yolo, parsed, sharedReply, imgBytes, jobId]() mutable {
                if (runner->MediaJobs().IsCancelRequested(jobId)) {
                    runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                    (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                    return;
                }
                runner->MediaJobs().MarkRunning(jobId);
                if (!yolo) {
                    const auto ensure = runner->EnsureRuntimeActiveForRequest(std::chrono::seconds(120));
                    if (ensure.outcome != EnsureActiveOutcome::Ready) {
                        runner->MediaJobs().MarkFailed(jobId, "runtime_suspended");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspended", ensure.detail.empty() ? "Runtime unavailable" : ensure.detail).ToJson(), 503));
                        return;
                    }
                    if (runner->MediaJobs().IsCancelRequested(jobId)) {
                        runner->MediaJobs().MarkCancelled(jobId, "runtime_suspending");
                        (*sharedReply)(JsonResponse(ApiError(503, "runtime_suspending", "Request cancelled for VRAM yield").ToJson(), 503));
                        return;
                    }
                    yolo = runner->YoloWorker();
                    if (!yolo) {
                        runner->MediaJobs().MarkFailed(jobId, "model_not_loaded");
                        (*sharedReply)(JsonResponse(ApiError(503, "model_not_loaded", "No YOLO vision model is loaded (--yolo-model)").ToJson(), 503));
                        return;
                    }
                }
                const auto t0 = Clock::now();
                DefaultServerLog().Info("http",
                    "admitted POST /v1/vision/detections bytes=" + std::to_string(imgBytes) +
                    " confidence=" + std::to_string(parsed->confidence) +
                    " max_detections=" + std::to_string(parsed->maxDetections));
                try {
                    const auto detections = yolo->DetectEncoded(
                        parsed->imageBytes, parsed->confidence, parsed->maxDetections);
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    DefaultServerLog().Info("http",
                        "finished POST /v1/vision/detections status=200 count=" + std::to_string(detections.size()) +
                        " duration_ms=" + std::to_string(ms));
                    Json::Value out(Json::objectValue);
                    out["object"] = "vision.detection.list";
                    out["model"] = runner->MediaModelId("yolo");
                    out["count"] = Json::UInt64(detections.size());
                    out["duration_ms"] = Json::Int64(ms);
                    Json::Value arr(Json::arrayValue);
                    for (const auto& d : detections) {
                        Json::Value item(Json::objectValue);
                        item["x1"] = d.x1;
                        item["y1"] = d.y1;
                        item["x2"] = d.x2;
                        item["y2"] = d.y2;
                        item["confidence"] = d.confidence;
                        item["class_id"] = d.classId;
                        item["class_name"] = d.className;
                        arr.append(std::move(item));
                    }
                    out["detections"] = std::move(arr);
                    runner->MediaJobs().MarkCompleted(jobId);
                    (*sharedReply)(JsonResponse(JsonText(out), 200));
                } catch (const MediaWorkerError& err) {
                    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
                    runner->MediaJobs().MarkFailed(jobId, err.Code());
                    DefaultServerLog().Warn("http",
                        "failed POST /v1/vision/detections status=" + std::to_string(err.HttpStatus()) +
                        " duration_ms=" + std::to_string(ms) + " error=" + err.what());
                    (*sharedReply)(JsonResponse(ApiError(err.HttpStatus(), err.Code(), err.what()).ToJson(), err.HttpStatus()));
                } catch (const std::exception& err) {
                    runner->MediaJobs().MarkFailed(jobId, "vision_failed");
                    DefaultServerLog().Error("http", std::string("failed POST /v1/vision/detections: ") + err.what());
                    (*sharedReply)(JsonResponse(ApiError(500, "vision_failed", err.what()).ToJson(), 500));
                }
            })) {
                runner->MediaJobs().MarkRejected(jobId, "server_busy");
                throw ApiError(429, "server_busy", "Media worker queue is full; retry shortly");
            }
        } catch (const ApiError& error) {
            DefaultServerLog().Warn("http",
                "rejected POST /v1/vision/detections status=" + std::to_string(error.httpStatus) +
                " error=" + error.what());
            reply(JsonResponse(error.ToJson(), error.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "vision_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    // Runtime VRAM Yield / Resume & Session State Cache APIs (available with or without --webui).
    auto formatLifecycleOpResponse = [](const LifecycleOpResult& res) {
        Json::Value out(Json::objectValue);
        out["ok"] = res.ok;
        out["elapsed_ms"] = Json::UInt64(res.elapsedMs);
        if (!res.ok) {
            out["error"]["code"] = res.errorCode.empty() ? "runtime_lifecycle_error" : res.errorCode;
            out["error"]["message"] = res.errorMessage;
        }
        if (res.vramAvailableBytes > 0 || res.vramRequiredBytes > 0) {
            out["vram_available_bytes"] = Json::UInt64(res.vramAvailableBytes);
            out["vram_required_bytes"] = Json::UInt64(res.vramRequiredBytes);
        }
        out["runtime"]["state"] = std::string(ToString(res.status.state));
        out["runtime"]["yield_level"] = static_cast<int>(res.status.yieldLevel);
        out["runtime"]["yield_level_name"] = std::string(ToString(res.status.yieldLevel));
        out["runtime"]["yield_scope"] = std::string(ToString(res.status.yieldScope));
        out["runtime"]["snapshot_tier"] = std::string(ToString(res.status.snapshotTier));
        out["runtime"]["auto_resume"] = res.status.autoResume;
        out["runtime"]["lease_id"] = res.status.leaseId;
        out["runtime"]["reason"] = res.status.reason;
        out["runtime"]["lease_expires_at_ms"] = Json::UInt64(res.status.leaseExpiresAtMs);
        out["runtime"]["lease_remaining_ms"] = Json::UInt64(res.status.leaseRemainingMs);
        out["runtime"]["suspended_at_ms"] = Json::UInt64(res.status.suspendedAtMs);
        out["runtime"]["preserved_sessions"] = Json::UInt64(res.status.preservedSessions);
        out["runtime"]["last_restored_sessions"] = Json::UInt64(res.status.lastRestoredSessions);
        out["runtime"]["exported_bytes"] = Json::UInt64(res.status.exportedBytes);
        out["runtime"]["vram_before_bytes"] = Json::UInt64(res.status.vramBeforeBytes);
        out["runtime"]["vram_after_bytes"] = Json::UInt64(res.status.vramAfterBytes);
        out["runtime"]["vram_reclaimed_bytes"] = Json::UInt64(res.status.vramReclaimedBytes);
        out["runtime"]["yield_count"] = Json::UInt64(res.status.yieldCount);
        out["runtime"]["resume_count"] = Json::UInt64(res.status.resumeCount);
        if (!res.status.lastError.empty()) {
            out["runtime"]["last_error"] = res.status.lastError;
        }
        return JsonResponse(JsonText(out), res.httpStatus);
    };

    app.registerHandler("/api/runtime/status", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        reply(JsonResponse(JsonText(runner->GetRuntimeStatusJson()), 200));
    }, {drogon::Get});

    app.registerHandler("/api/runtime/yield", [runner, formatLifecycleOpResponse](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (runner->IsStopping()) {
                throw ApiError(503, "server_stopping", "Server is stopping");
            }
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            const std::string body(request->body());
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            if (!runner->PostControlJob([runner, formatLifecycleOpResponse, body, sharedReply] {
                try {
                    const auto res = runner->HandleRuntimeYield(body);
                    (*sharedReply)(formatLifecycleOpResponse(res));
                } catch (const ApiError& err) {
                    (*sharedReply)(JsonResponse(err.ToJson(), err.httpStatus));
                } catch (const std::exception& err) {
                    (*sharedReply)(JsonResponse(ApiError(500, "yield_failed", err.what()).ToJson(), 500));
                }
            })) {
                throw ApiError(503, "server_stopping", "Control plane is shutting down");
            }
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "yield_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/api/runtime/resume", [runner, formatLifecycleOpResponse](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (!runner->IsReady()) {
                throw ApiError(503, "server_initializing", "Models are still loading; please wait");
            }
            if (runner->IsStopping()) {
                throw ApiError(503, "server_stopping", "Server is stopping");
            }
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            const std::string body(request->body());
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            if (!runner->PostControlJob([runner, formatLifecycleOpResponse, body, sharedReply] {
                try {
                    const auto res = runner->HandleRuntimeResume(body);
                    (*sharedReply)(formatLifecycleOpResponse(res));
                } catch (const ApiError& err) {
                    (*sharedReply)(JsonResponse(err.ToJson(), err.httpStatus));
                } catch (const std::exception& err) {
                    (*sharedReply)(JsonResponse(ApiError(500, "resume_failed", err.what()).ToJson(), 500));
                }
            })) {
                throw ApiError(503, "server_stopping", "Control plane is shutting down");
            }
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "resume_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/api/runtime/prefetch", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (runner->IsStopping()) {
                throw ApiError(503, "server_stopping", "Server is stopping");
            }
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            int httpStatus = 202;
            const Json::Value out = runner->HandleRuntimePrefetch(request->body(), httpStatus);
            reply(JsonResponse(JsonText(out), httpStatus));
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "prefetch_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/api/cache/status", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        reply(JsonResponse(JsonText(runner->GetCacheStatusJson()), 200));
    }, {drogon::Get});

    app.registerHandler("/api/cache/entries", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
        reply(JsonResponse(JsonText(runner->GetCacheEntriesJson()), 200));
    }, {drogon::Get});

    app.registerHandler("/api/cache/entries", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            const std::string key = request->getParameter("key");
            const std::string inc = request->getParameter("include_pinned");
            const bool includePinned = (inc == "1" || inc == "true" || inc == "yes");
            reply(JsonResponse(JsonText(runner->HandleCacheDelete(key, includePinned)), 200));
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "cache_delete_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Delete});

    app.registerHandler("/api/cache/flush", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            auto sharedReply = std::make_shared<HttpReply>(std::move(reply));
            if (!runner->PostControlJob([runner, sharedReply] {
                try {
                    (*sharedReply)(JsonResponse(JsonText(runner->HandleCacheFlush()), 200));
                } catch (const ApiError& err) {
                    (*sharedReply)(JsonResponse(err.ToJson(), err.httpStatus));
                } catch (const std::exception& err) {
                    (*sharedReply)(JsonResponse(ApiError(500, "cache_flush_failed", err.what()).ToJson(), 500));
                }
            })) {
                throw ApiError(503, "server_stopping", "Control plane is shutting down");
            }
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        }
    }, {drogon::Post});

    app.registerHandler("/api/cache/pin", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            reply(JsonResponse(JsonText(runner->HandleCachePin(request->body())), 200));
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "cache_pin_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    app.registerHandler("/api/cache/evict", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
        try {
            if (ContentTypeBase(request->getHeader("content-type")) != "application/json") {
                throw ApiError(415, "unsupported_media_type", "Use application/json");
            }
            reply(JsonResponse(JsonText(runner->HandleCacheEvict(request->body())), 200));
        } catch (const ApiError& err) {
            reply(JsonResponse(err.ToJson(), err.httpStatus));
        } catch (const std::exception& err) {
            reply(JsonResponse(ApiError(500, "cache_evict_failed", err.what()).ToJson(), 500));
        }
    }, {drogon::Post});

    if (options.enableWebUi) {
        struct GzipAssetCache {
            std::mutex mutex;
            std::unordered_map<std::string, std::string> byKey;

            const std::string* GetOrCompress(std::string_view key, std::string_view body) {
                std::lock_guard<std::mutex> lock(mutex);
                const std::string mapKey(key);
                auto it = byKey.find(mapKey);
                if (it != byKey.end()) return &it->second;
                std::string compressed = drogon::utils::gzipCompress(body.data(), body.size());
                if (compressed.empty()) return nullptr;
                auto [inserted, _] = byKey.emplace(mapKey, std::move(compressed));
                return &inserted->second;
            }
        };
        auto gzipCache = std::make_shared<GzipAssetCache>();

        // Pass a prvalue lambda to each registerHandler() call: Drogon 1.9.11
        // instantiates HttpBinder<FUNCTION> without std::decay_t, so passing an
        // lvalue stateful lambda binds a dangling reference to the stack local.
        const auto makeServeWebUi = [sharedWebUi, gzipCache]() {
            return [sharedWebUi, gzipCache](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
                if (request->path() == "/favicon.ico") {
                    auto response = drogon::HttpResponse::newHttpResponse();
                    response->setStatusCode(drogon::k204NoContent);
                    response->addHeader("Cache-Control", "no-cache");
                    reply(response);
                    return;
                }
                const auto asset = (sharedWebUi && sharedWebUi->lookup)
                    ? sharedWebUi->lookup(request->path())
                    : std::optional<WebUiAssetView>{};
                if (!asset) {
                    reply(JsonResponse(ApiError(404, "not_found", "Unknown endpoint").ToJson(), 404));
                    return;
                }
                const std::string_view cacheControl =
                    WebUiAssetCacheControl(request->path(), asset->contentType);
                const bool compressible = ShouldGzipWebUiAsset(asset->contentType);
                if (!asset->etag.empty() &&
                    IfNoneMatchMatches(request->getHeader("if-none-match"), asset->etag)) {
                    auto response = drogon::HttpResponse::newHttpResponse();
                    response->setStatusCode(drogon::k304NotModified);
                    response->addHeader("ETag", std::string(asset->etag));
                    response->addHeader("Cache-Control", std::string(cacheControl));
                    if (compressible) {
                        response->addHeader("Vary", "Accept-Encoding");
                    }
                    reply(response);
                    return;
                }
                auto response = drogon::HttpResponse::newHttpResponse();
                response->setStatusCode(drogon::k200OK);
                response->setContentTypeString(std::string(asset->contentType));
                if (!asset->etag.empty()) {
                    response->addHeader("ETag", std::string(asset->etag));
                }
                response->addHeader("Cache-Control", std::string(cacheControl));
                if (compressible) {
                    response->addHeader("Vary", "Accept-Encoding");
                    if (AcceptsGzipEncoding(request->getHeader("accept-encoding"))) {
                        const std::string_view cacheKey =
                            asset->etag.empty() ? std::string_view(request->path()) : asset->etag;
                        if (const std::string* gz = gzipCache->GetOrCompress(cacheKey, asset->body)) {
                            response->addHeader("Content-Encoding", "gzip");
                            response->setBody(*gz);
                            reply(response);
                            return;
                        }
                    }
                }
                response->setBody(std::string(asset->body));
                reply(response);
            };
        };
        for (const std::string_view route : sharedWebUi->routes) {
            app.registerHandler(std::string(route), makeServeWebUi(), {drogon::Get});
        }
        app.registerHandler("/favicon.ico", makeServeWebUi(), {drogon::Get});

        app.registerHandler("/api/telemetry", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
            DefaultServerLog().Verbose("http", "GET /api/telemetry");
            reply(JsonResponse(JsonText(runner->TelemetryReport())));
        }, {drogon::Get});

        app.registerHandler("/api/cache/lock", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
            try {
                if (!runner->IsReady()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                simdjson::dom::parser parser;
                simdjson::dom::element root;
                simdjson::dom::object obj;
                const auto& body = request->body();
                if (parser.parse(body.data(), body.size()).get(root) != simdjson::SUCCESS ||
                    root.get_object().get(obj) != simdjson::SUCCESS) {
                    throw ApiError(400, "invalid_json", "Expected a valid JSON object");
                }
                bool hasLocked = false;
                bool locked = false;
                std::optional<uint64_t> sessionIdOpt;
                std::optional<uint64_t> idOpt;
                for (auto field : obj) {
                    const std::string_view key = field.key;
                    if (key == "locked") {
                        if (hasLocked) {
                            throw ApiError(400, "invalid_parameter", "Duplicate field 'locked'", "locked");
                        }
                        bool b = false;
                        if (field.value.get_bool().get(b) != simdjson::SUCCESS) {
                            throw ApiError(400, "invalid_parameter", "locked must be a boolean", "locked");
                        }
                        hasLocked = true;
                        locked = b;
                    } else if (key == "session_id" || key == "id") {
                        if ((key == "session_id" && sessionIdOpt) || (key == "id" && idOpt)) {
                            throw ApiError(400, "invalid_parameter", "Duplicate field '" + std::string(key) + "'", std::string(key));
                        }
                        uint64_t sid = 0;
                        if (field.value.is_uint64()) {
                            if (field.value.get_uint64().get(sid) != simdjson::SUCCESS || sid == 0) {
                                throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                            }
                        } else if (field.value.is_int64()) {
                            int64_t signedSid = 0;
                            if (field.value.get_int64().get(signedSid) != simdjson::SUCCESS || signedSid <= 0) {
                                throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                            }
                            sid = static_cast<uint64_t>(signedSid);
                        } else {
                            throw ApiError(400, "invalid_parameter", "session_id must be a positive integer", std::string(key));
                        }
                        if (key == "session_id") sessionIdOpt = sid;
                        else idOpt = sid;
                    } else {
                        throw ApiError(400, "invalid_parameter", "Unknown field: " + std::string(key), std::string(key));
                    }
                }
                if (!hasLocked) {
                    throw ApiError(400, "invalid_parameter", "Missing required boolean field 'locked'", "locked");
                }
                if (!sessionIdOpt && !idOpt) {
                    throw ApiError(400, "invalid_parameter", "Missing required 'session_id' (or 'id')", "session_id");
                }
                if (sessionIdOpt && idOpt && *sessionIdOpt != *idOpt) {
                    throw ApiError(400, "invalid_parameter", "Conflicting 'session_id' and 'id' values", "session_id");
                }
                const uint64_t targetId = sessionIdOpt ? *sessionIdOpt : *idOpt;
                std::string state;
                if (!runner->SetSessionLock(targetId, locked, state)) {
                    throw ApiError(404, "not_found", "Session not found or already released");
                }
                Json::Value out(Json::objectValue);
                out["ok"] = true;
                out["session_id"] = Json::UInt64(targetId);
                out["locked"] = locked;
                out["state"] = state;
                reply(JsonResponse(JsonText(out)));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("http", std::string("POST /api/cache/lock rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                reply(JsonResponse(ApiError(400, "invalid_request", std::string(error.what()).substr(0, 512)).ToJson(), 400));
            }
        }, {drogon::Post});

        app.registerHandler("/api/config", [runner](const drogon::HttpRequestPtr&, HttpReply&& reply) {
            DefaultServerLog().Debug("http", "GET /api/config");
            Json::Value report = runner->GetConfigReport();
            report["initializing"] = !runner->IsReady();
            reply(JsonResponse(JsonText(report)));
        }, {drogon::Get});

        app.registerHandler("/api/config", [runner](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
            try {
                if (!runner->IsReady()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                reply(JsonResponse(JsonText(runner->UpdateConfig(request->body()))));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("config", std::string("POST /api/config rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                DefaultServerLog().Error("config", std::string("POST /api/config failed: ") + error.what());
                reply(JsonResponse(ApiError(500, "config_save_failed", std::string(error.what()).substr(0, 512)).ToJson(), 500));
            }
        }, {drogon::Post});

        app.registerHandler("/api/restart", [runner, &app, &stopRequested](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
            try {
                if (!runner->IsReady()) {
                    throw ApiError(503, "server_initializing", "Models are still loading; please wait");
                }
                if (runner->IsStopping()) {
                    throw ApiError(503, "server_stopping", "Server is stopping");
                }
                const auto& contentType = request->getHeader("content-type");
                if (ContentTypeBase(contentType) != "application/json") {
                    throw ApiError(415, "unsupported_media_type", "Use application/json");
                }
                const Json::Value out = runner->RequestRestart(request->body());
                DefaultServerLog().Info("server",
                    "Restart requested via /api/restart (target=" + out["host"].asString() + ":" +
                    std::to_string(out["port"].asUInt()) + ")");
                reply(JsonResponse(JsonText(out), 202));
                app.getLoop()->runAfter(0.15, [&stopRequested] { stopRequested.store(true); });
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("server", std::string("POST /api/restart rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            } catch (const std::exception& error) {
                DefaultServerLog().Error("server", std::string("POST /api/restart failed: ") + error.what());
                reply(JsonResponse(ApiError(500, "restart_failed", std::string(error.what()).substr(0, 512)).ToJson(), 500));
            }
        }, {drogon::Post});

        app.registerHandler("/api/logs", [](const drogon::HttpRequestPtr& request, HttpReply&& reply) {
            try {
                uint64_t since = 0;
                const auto& sinceStr = request->getParameter("since");
                if (!sinceStr.empty()) {
                    const auto res = std::from_chars(sinceStr.data(), sinceStr.data() + sinceStr.size(), since);
                    if (res.ec != std::errc{} || res.ptr != sinceStr.data() + sinceStr.size()) {
                        throw ApiError(400, "invalid_parameter", "since must be an unsigned integer", "since");
                    }
                }
                size_t limit = 200;
                const auto& limitStr = request->getParameter("limit");
                if (!limitStr.empty()) {
                    size_t parsedLimit = 0;
                    const auto res = std::from_chars(limitStr.data(), limitStr.data() + limitStr.size(), parsedLimit);
                    if (res.ec != std::errc{} || res.ptr != limitStr.data() + limitStr.size() ||
                        parsedLimit < 1 || parsedLimit > ServerLog::kDefaultMaxEntries) {
                        throw ApiError(400, "invalid_parameter", "limit must be in 1..500", "limit");
                    }
                    limit = parsedLimit;
                }
                std::optional<aila::LogLevel> minLevel;
                const auto& levelStr = request->getParameter("level");
                if (!levelStr.empty()) {
                    minLevel = TryParseLogLevel(levelStr);
                    if (!minLevel) {
                        throw ApiError(400, "invalid_parameter", "Invalid log level filter", "level");
                    }
                }
                DefaultServerLog().Verbose("http", "GET /api/logs");
                reply(JsonResponse(JsonText(DefaultServerLog().QueryJson(since, limit, minLevel))));
            } catch (const ApiError& error) {
                DefaultServerLog().Warn("http", std::string("GET /api/logs rejected: ") + error.what());
                reply(JsonResponse(error.ToJson(), error.httpStatus));
            }
        }, {drogon::Get});
    }
}

} // namespace aila::server
