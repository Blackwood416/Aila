if(NOT DEFINED INPUT_DIR OR NOT DEFINED OUTPUT_DIR)
    message(FATAL_ERROR "EmbedWebUi.cmake requires -DINPUT_DIR and -DOUTPUT_DIR")
endif()

file(MAKE_DIRECTORY "${OUTPUT_DIR}")

function(aila_encode_asset_path src_path var_name out_var)
    if(NOT EXISTS "${src_path}")
        message(FATAL_ERROR "Missing WebUI asset: ${src_path}")
    endif()
    file(READ "${src_path}" hex_data HEX)
    if(hex_data STREQUAL "")
        message(FATAL_ERROR "Empty WebUI asset: ${src_path}")
    endif()
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," c_bytes "${hex_data}")
    string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){24})" "\\1\n    " c_bytes "${c_bytes}")
    set(${out_var} "constexpr unsigned char ${var_name}[] = {\n    ${c_bytes}\n};\n" PARENT_SCOPE)
endfunction()

function(aila_encode_asset filename var_name out_var)
    aila_encode_asset_path("${INPUT_DIR}/${filename}" "${var_name}" encoded_decl)
    set(${out_var} "${encoded_decl}" PARENT_SCOPE)
endfunction()

if(NOT DEFINED LOGO_PATH OR LOGO_PATH STREQUAL "")
    set(LOGO_PATH "${INPUT_DIR}/../../../assets/logo.svg")
endif()

if(NOT DEFINED BANNER_PATH OR BANNER_PATH STREQUAL "")
    set(BANNER_PATH "${INPUT_DIR}/../../../assets/banner.svg")
endif()

aila_encode_asset("index.html" "kIndexHtmlBytes" index_html_decl)
aila_encode_asset("app.css" "kAppCssBytes" app_css_decl)
aila_encode_asset("i18n.js" "kI18nJsBytes" i18n_js_decl)
aila_encode_asset("markdown.js" "kMarkdownJsBytes" markdown_js_decl)
aila_encode_asset("extras.js" "kExtrasJsBytes" extras_js_decl)
aila_encode_asset("monitor.js" "kMonitorJsBytes" monitor_js_decl)
aila_encode_asset("app.js" "kAppJsBytes" app_js_decl)
aila_encode_asset_path("${LOGO_PATH}" "kLogoSvgBytes" logo_svg_decl)
aila_encode_asset_path("${BANNER_PATH}" "kBannerSvgBytes" banner_svg_decl)

file(WRITE "${OUTPUT_DIR}/WebUiAssets.hpp"
"#pragma once

#include <string_view>

namespace aila::server {

struct WebUiAsset {
    std::string_view contentType;
    std::string_view body;
};

const WebUiAsset* FindWebUiAsset(std::string_view path) noexcept;

} // namespace aila::server
")

file(WRITE "${OUTPUT_DIR}/WebUiAssets.cpp"
"#include \"WebUiAssets.hpp\"

namespace aila::server {
namespace {

${index_html_decl}
${app_css_decl}
${i18n_js_decl}
${markdown_js_decl}
${extras_js_decl}
${monitor_js_decl}
${app_js_decl}
${logo_svg_decl}
${banner_svg_decl}
} // namespace

const WebUiAsset* FindWebUiAsset(std::string_view path) noexcept {
    static const WebUiAsset kIndexHtml{
        \"text/html; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kIndexHtmlBytes), sizeof(kIndexHtmlBytes))};
    static const WebUiAsset kAppCss{
        \"text/css; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kAppCssBytes), sizeof(kAppCssBytes))};
    static const WebUiAsset kI18nJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kI18nJsBytes), sizeof(kI18nJsBytes))};
    static const WebUiAsset kMarkdownJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kMarkdownJsBytes), sizeof(kMarkdownJsBytes))};
    static const WebUiAsset kExtrasJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kExtrasJsBytes), sizeof(kExtrasJsBytes))};
    static const WebUiAsset kMonitorJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kMonitorJsBytes), sizeof(kMonitorJsBytes))};
    static const WebUiAsset kAppJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kAppJsBytes), sizeof(kAppJsBytes))};
    static const WebUiAsset kLogoSvg{
        \"image/svg+xml; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kLogoSvgBytes), sizeof(kLogoSvgBytes))};

    static const WebUiAsset kBannerSvg{
        \"image/svg+xml; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kBannerSvgBytes), sizeof(kBannerSvgBytes))};

    if (path == \"/\" || path == \"/index.html\") return &kIndexHtml;
    if (path == \"/app.css\") return &kAppCss;
    if (path == \"/i18n.js\") return &kI18nJs;
    if (path == \"/markdown.js\") return &kMarkdownJs;
    if (path == \"/extras.js\") return &kExtrasJs;
    if (path == \"/monitor.js\") return &kMonitorJs;
    if (path == \"/app.js\") return &kAppJs;
    if (path == \"/logo.svg\" || path == \"/favicon.svg\") return &kLogoSvg;
    if (path == \"/banner.svg\") return &kBannerSvg;
    return nullptr;
}

} // namespace aila::server
")
