#include "server/TuiDashboard.hpp"
#include "server/TuiHttpClient.hpp"

#include <algorithm>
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
        << "  --dump WxH               Render single snapshot frame at WxH and exit\n"
        << "  --refresh-ms N           Refresh interval in ms, 50..5000 (default: 250)\n"
        << "  --help, -h               Show this help\n";
}

bool ParseWxH(std::string_view spec, int& cols, int& rows) {
    const size_t x = spec.find('x');
    if (x == std::string_view::npos) return false;
    const int w = std::atoi(std::string(spec.substr(0, x)).c_str());
    const int h = std::atoi(std::string(spec.substr(x + 1)).c_str());
    if (w < 40 || h < 16 || w > 400 || h > 200) return false;
    cols = w;
    rows = h;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    aila::server::tui::TuiAppOptions opts;
    opts.demo = true;
    bool explicitDemo = false;
    if (const char* envKey = std::getenv("AILA_SERVER_API_KEY")) {
        if (*envKey != '\0') opts.apiKey = envKey;
    }

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i] ? argv[i] : "");
        auto needVal = [&](std::string_view flag) -> std::string_view {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i] ? argv[i] : "";
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else if (arg == "--demo") {
            opts.demo = true;
            explicitDemo = true;
        } else if (arg == "--attach" || arg == "--url") {
            opts.serverUrl = std::string(needVal(arg));
            if (!explicitDemo) opts.demo = false;
        } else if (arg == "--api-key") {
            opts.apiKey = std::string(needVal(arg));
        } else if (arg == "--compact") {
            opts.compactBanner = true;
        } else if (arg == "--plain") {
            opts.plainMode = true;
        } else if (arg == "--refresh-ms") {
            opts.refreshMs = std::clamp(std::atoi(std::string(needVal(arg)).c_str()), 50, 5000);
        } else if (arg == "--scenario") {
            const auto v = needVal(arg);
            if (v == "generating") opts.demoScenario = aila::server::tui::TuiDemoScenario::Generating;
            else if (v == "prefilling") opts.demoScenario = aila::server::tui::TuiDemoScenario::Prefilling;
            else if (v == "idle") opts.demoScenario = aila::server::tui::TuiDemoScenario::Idle;
            else if (v == "alert") opts.demoScenario = aila::server::tui::TuiDemoScenario::Alert;
            else {
                std::cerr << "Unknown --scenario: " << v << "\n";
                return 2;
            }
        } else if (arg == "--view") {
            const auto v = needVal(arg);
            if (v == "1" || v == "overview") opts.initialTab = aila::server::tui::TuiTab::Overview;
            else if (v == "2" || v == "requests") opts.initialTab = aila::server::tui::TuiTab::Requests;
            else if (v == "3" || v == "logs") opts.initialTab = aila::server::tui::TuiTab::Logs;
            else if (v == "4" || v == "config") opts.initialTab = aila::server::tui::TuiTab::Config;
            else {
                std::cerr << "Unknown --view: " << v << "\n";
                return 2;
            }
        } else if (arg == "--dump") {
            if (!ParseWxH(needVal(arg), opts.dumpCols, opts.dumpRows)) {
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
