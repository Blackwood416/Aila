#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

void PrintUsage() {
    std::cout
        << "AilaTuiPreview - Terminal monitor for AilaServer (bipolar monochrome)\n\n"
        << "Usage:\n"
        << "  AilaTuiPreview [options]\n\n"
        << "Options:\n"
        << "  --demo                   Run offline synthetic demo telemetry (default unless --attach)\n"
        << "  --attach URL, --url URL  Attach to running AilaServer HTTP endpoint (e.g. http://127.0.0.1:8080)\n"
        << "  --api-key KEY            Bearer API key (or AILA_SERVER_API_KEY env)\n"
        << "  --scenario NAME          Demo scenario: generating | prefilling | idle | alert\n"
        << "  --view NAME              Initial tab: 1/overview | 2/requests | 3/logs | 4/config\n"
        << "  --compact                Use compact 2-row bipolar header\n"
        << "  --plain                  Disable ANSI colors and Unicode box drawing\n"
        << "  --seam MODE              Diagonal seam: block (default), smooth (Powerline), tri\n"
        << "  --dump WxH               Render single snapshot frame at WxH and exit\n"
        << "  --refresh-ms N           Refresh interval in ms, 50..5000 (default: 250)\n"
        << "  --help, -h               Show this help\n";
}

std::string ReadEnvOrEmpty(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || !buf) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

bool ParseStrictUnsignedRange(std::string_view v, uint64_t minVal, uint64_t maxVal, uint64_t& out) {
    if (v.empty()) return false;
    const auto rc = std::from_chars(v.data(), v.data() + v.size(), out);
    return rc.ec == std::errc{} && rc.ptr == v.data() + v.size() && out >= minVal && out <= maxVal;
}

bool HasControlChars(std::string_view s) noexcept {
    for (unsigned char ch : s) {
        if (ch < 0x20u || ch == 0x7Fu) return true;
    }
    return false;
}

bool ParseWxH(std::string_view spec, int& cols, int& rows) {
    const size_t x = spec.find('x');
    if (x == std::string_view::npos) return false;
    uint64_t w = 0, h = 0;
    if (!ParseStrictUnsignedRange(spec.substr(0, x), 40, 400, w) ||
        !ParseStrictUnsignedRange(spec.substr(x + 1), 16, 200, h)) return false;
    cols = static_cast<int>(w);
    rows = static_cast<int>(h);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    aila::server::tui::TuiAppOptions opts;
    opts.demo = true;
    bool explicitDemo = false;
    if (std::string envKey = ReadEnvOrEmpty("AILA_SERVER_API_KEY"); !envKey.empty()) {
        if (HasControlChars(envKey) || envKey.size() > 512) {
            std::cerr << "Invalid AILA_SERVER_API_KEY\n";
            return 2;
        }
        opts.apiKey = std::move(envKey);
    }

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i] ? argv[i] : "");
        std::string_view name = arg;
        std::string_view inlineVal;
        bool hasInline = false;
        if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
            if (const size_t eq = arg.find('='); eq != std::string_view::npos) {
                name = arg.substr(0, eq);
                inlineVal = arg.substr(eq + 1);
                hasInline = true;
            }
        }
        auto needVal = [&](std::string_view flag) -> std::string_view {
            if (hasInline) return inlineVal;
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i] ? argv[i] : "";
        };

        if (name == "--help" || name == "-h") {
            PrintUsage();
            return 0;
        } else if (name == "--demo") {
            opts.demo = true;
            explicitDemo = true;
        } else if (name == "--attach" || name == "--url") {
            opts.serverUrl = std::string(needVal(name));
            if (!explicitDemo) opts.demo = false;
        } else if (name == "--api-key") {
            const auto k = needVal(name);
            if (HasControlChars(k) || k.size() > 512) {
                std::cerr << "Invalid --api-key\n";
                return 2;
            }
            opts.apiKey = std::string(k);
        } else if (name == "--compact" || name == "--tui-compact") {
            opts.compactBanner = true;
        } else if (name == "--plain" || name == "--tui-plain") {
            opts.plainMode = true;
        } else if (name == "--seam" || name == "--tui-seam") {
            const auto v = needVal(name);
            if (v == "block") opts.seamMode = aila::server::tui::TuiSeamMode::Block;
            else if (v == "smooth" || v == "powerline") opts.seamMode = aila::server::tui::TuiSeamMode::Powerline;
            else if (v == "tri" || v == "triangle") opts.seamMode = aila::server::tui::TuiSeamMode::Triangle;
            else { std::cerr << "Unknown --seam: " << v << "\n"; return 2; }
        } else if (name == "--refresh-ms" || name == "--tui-refresh-ms") {
            uint64_t ms = 0;
            if (!ParseStrictUnsignedRange(needVal(name), 50, 5000, ms)) {
                std::cerr << "Invalid --refresh-ms (expected 50..5000)\n";
                return 2;
            }
            opts.refreshMs = static_cast<int>(ms);
        } else if (name == "--scenario") {
            const auto v = needVal(name);
            if (v == "generating") opts.demoScenario = aila::server::tui::TuiDemoScenario::Generating;
            else if (v == "prefilling") opts.demoScenario = aila::server::tui::TuiDemoScenario::Prefilling;
            else if (v == "idle") opts.demoScenario = aila::server::tui::TuiDemoScenario::Idle;
            else if (v == "alert") opts.demoScenario = aila::server::tui::TuiDemoScenario::Alert;
            else {
                std::cerr << "Unknown --scenario: " << v << "\n";
                return 2;
            }
        } else if (name == "--view") {
            const auto v = needVal(name);
            if (v == "1" || v == "overview") opts.initialTab = aila::server::tui::TuiTab::Overview;
            else if (v == "2" || v == "requests") opts.initialTab = aila::server::tui::TuiTab::Requests;
            else if (v == "3" || v == "logs") opts.initialTab = aila::server::tui::TuiTab::Logs;
            else if (v == "4" || v == "config") opts.initialTab = aila::server::tui::TuiTab::Config;
            else {
                std::cerr << "Unknown --view: " << v << "\n";
                return 2;
            }
        } else if (name == "--dump") {
            if (!ParseWxH(needVal(name), opts.dumpCols, opts.dumpRows)) {
                std::cerr << "Invalid --dump geometry (expected WxH, e.g. 136x38)\n";
                return 2;
            }
            opts.dumpSnapshot = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    return aila::server::tui::RunTuiApp(opts);
}
