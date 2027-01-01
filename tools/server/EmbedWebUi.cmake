if(NOT DEFINED INPUT_DIR OR NOT DEFINED OUTPUT_DIR)
    message(FATAL_ERROR "EmbedWebUi.cmake requires -DINPUT_DIR and -DOUTPUT_DIR")
endif()

file(MAKE_DIRECTORY "${OUTPUT_DIR}")

function(aila_encode_asset_path src_path var_name out_var etag_out_var)
    if(NOT EXISTS "${src_path}")
        message(FATAL_ERROR "Missing WebUI asset: ${src_path}")
    endif()
    file(SHA256 "${src_path}" sha256_hex)
    string(SUBSTRING "${sha256_hex}" 0 32 etag_hex)
    file(READ "${src_path}" hex_data HEX)
    if(hex_data STREQUAL "")
        message(FATAL_ERROR "Empty WebUI asset: ${src_path}")
    endif()
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," c_bytes "${hex_data}")
    string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){24})" "\\1\n    " c_bytes "${c_bytes}")
    set(${out_var} "constexpr unsigned char ${var_name}[] = {\n    ${c_bytes}\n};\n" PARENT_SCOPE)
    set(${etag_out_var} "${etag_hex}" PARENT_SCOPE)
endfunction()

function(aila_encode_asset filename var_name out_var etag_out_var)
    aila_encode_asset_path("${INPUT_DIR}/${filename}" "${var_name}" encoded_decl etag_hex)
    set(${out_var} "${encoded_decl}" PARENT_SCOPE)
    set(${etag_out_var} "${etag_hex}" PARENT_SCOPE)
endfunction()

if(NOT DEFINED LOGO_PATH OR LOGO_PATH STREQUAL "")
    set(LOGO_PATH "${INPUT_DIR}/../../../assets/logo.svg")
endif()

if(NOT DEFINED BANNER_PATH OR BANNER_PATH STREQUAL "")
    set(BANNER_PATH "${INPUT_DIR}/../../../assets/banner.svg")
endif()

aila_encode_asset("index.html" "kIndexHtmlBytes" index_html_decl index_html_etag)
aila_encode_asset("app.css" "kAppCssBytes" app_css_decl app_css_etag)
aila_encode_asset("i18n.js" "kI18nJsBytes" i18n_js_decl i18n_js_etag)
aila_encode_asset("markdown.js" "kMarkdownJsBytes" markdown_js_decl markdown_js_etag)
aila_encode_asset("extras.js" "kExtrasJsBytes" extras_js_decl extras_js_etag)
aila_encode_asset("monitor.js" "kMonitorJsBytes" monitor_js_decl monitor_js_etag)
aila_encode_asset("app.js" "kAppJsBytes" app_js_decl app_js_etag)
aila_encode_asset("vendor/katex/katex.min.css" "kKatexCssBytes" katex_css_decl katex_css_etag)
aila_encode_asset("vendor/katex/katex.min.js" "kKatexJsBytes" katex_js_decl katex_js_etag)
aila_encode_asset_path("${LOGO_PATH}" "kLogoSvgBytes" logo_svg_decl logo_svg_etag)
aila_encode_asset_path("${BANNER_PATH}" "kBannerSvgBytes" banner_svg_decl banner_svg_etag)

file(GLOB katex_font_files LIST_DIRECTORIES false "${INPUT_DIR}/vendor/katex/fonts/*.woff2")
list(SORT katex_font_files)
if(NOT katex_font_files)
    message(FATAL_ERROR "Missing KaTeX woff2 fonts in ${INPUT_DIR}/vendor/katex/fonts")
endif()

set(katex_font_decls "")
set(katex_font_assets "")
set(katex_font_lookup "")
set(katex_font_routes "")
set(font_idx 0)
foreach(font_file IN LISTS katex_font_files)
    get_filename_component(font_name "${font_file}" NAME)
    set(var_bytes "kKatexFont${font_idx}Bytes")
    set(var_asset "kKatexFont${font_idx}")
    aila_encode_asset_path("${font_file}" "${var_bytes}" one_decl one_etag)
    string(APPEND katex_font_decls "${one_decl}")
    string(APPEND katex_font_assets
        "    static const WebUiAsset ${var_asset}{\n"
        "        \"font/woff2\",\n"
        "        std::string_view(reinterpret_cast<const char*>(${var_bytes}), sizeof(${var_bytes})),\n"
        "        \"\\\"${one_etag}\\\"\"};\n")
    string(APPEND katex_font_lookup
        "    if (path == \"/vendor/katex/fonts/${font_name}\") return &${var_asset};\n")
    string(APPEND katex_font_routes
        "        \"/vendor/katex/fonts/${font_name}\",\n")
    math(EXPR font_idx "${font_idx} + 1")
endforeach()

file(WRITE "${OUTPUT_DIR}/WebUiAssets.hpp"
"#pragma once

#include <string_view>
#include <vector>

namespace aila::server {

struct WebUiAsset {
    std::string_view contentType;
    std::string_view body;
    std::string_view etag;
};

const WebUiAsset* FindWebUiAsset(std::string_view path) noexcept;
const std::vector<std::string_view>& AllWebUiAssetPaths() noexcept;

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
${katex_css_decl}
${katex_js_decl}
${logo_svg_decl}
${banner_svg_decl}
${katex_font_decls}
} // namespace

const WebUiAsset* FindWebUiAsset(std::string_view path) noexcept {
    static const WebUiAsset kIndexHtml{
        \"text/html; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kIndexHtmlBytes), sizeof(kIndexHtmlBytes)),
        \"\\\"${index_html_etag}\\\"\"};
    static const WebUiAsset kAppCss{
        \"text/css; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kAppCssBytes), sizeof(kAppCssBytes)),
        \"\\\"${app_css_etag}\\\"\"};
    static const WebUiAsset kI18nJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kI18nJsBytes), sizeof(kI18nJsBytes)),
        \"\\\"${i18n_js_etag}\\\"\"};
    static const WebUiAsset kMarkdownJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kMarkdownJsBytes), sizeof(kMarkdownJsBytes)),
        \"\\\"${markdown_js_etag}\\\"\"};
    static const WebUiAsset kExtrasJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kExtrasJsBytes), sizeof(kExtrasJsBytes)),
        \"\\\"${extras_js_etag}\\\"\"};
    static const WebUiAsset kMonitorJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kMonitorJsBytes), sizeof(kMonitorJsBytes)),
        \"\\\"${monitor_js_etag}\\\"\"};
    static const WebUiAsset kAppJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kAppJsBytes), sizeof(kAppJsBytes)),
        \"\\\"${app_js_etag}\\\"\"};
    static const WebUiAsset kKatexCss{
        \"text/css; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kKatexCssBytes), sizeof(kKatexCssBytes)),
        \"\\\"${katex_css_etag}\\\"\"};
    static const WebUiAsset kKatexJs{
        \"application/javascript; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kKatexJsBytes), sizeof(kKatexJsBytes)),
        \"\\\"${katex_js_etag}\\\"\"};
    static const WebUiAsset kLogoSvg{
        \"image/svg+xml; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kLogoSvgBytes), sizeof(kLogoSvgBytes)),
        \"\\\"${logo_svg_etag}\\\"\"};
    static const WebUiAsset kBannerSvg{
        \"image/svg+xml; charset=utf-8\",
        std::string_view(reinterpret_cast<const char*>(kBannerSvgBytes), sizeof(kBannerSvgBytes)),
        \"\\\"${banner_svg_etag}\\\"\"};
${katex_font_assets}
    if (path == \"/\" || path == \"/index.html\") return &kIndexHtml;
    if (path == \"/app.css\") return &kAppCss;
    if (path == \"/i18n.js\") return &kI18nJs;
    if (path == \"/markdown.js\") return &kMarkdownJs;
    if (path == \"/extras.js\") return &kExtrasJs;
    if (path == \"/monitor.js\") return &kMonitorJs;
    if (path == \"/app.js\") return &kAppJs;
    if (path == \"/vendor/katex/katex.min.css\") return &kKatexCss;
    if (path == \"/vendor/katex/katex.min.js\") return &kKatexJs;
    if (path == \"/logo.svg\" || path == \"/favicon.svg\") return &kLogoSvg;
    if (path == \"/banner.svg\") return &kBannerSvg;
${katex_font_lookup}    return nullptr;
}

const std::vector<std::string_view>& AllWebUiAssetPaths() noexcept {
    static const std::vector<std::string_view> kPaths = {
        \"/\",
        \"/index.html\",
        \"/app.css\",
        \"/i18n.js\",
        \"/markdown.js\",
        \"/extras.js\",
        \"/monitor.js\",
        \"/app.js\",
        \"/vendor/katex/katex.min.css\",
        \"/vendor/katex/katex.min.js\",
        \"/logo.svg\",
        \"/banner.svg\",
        \"/favicon.svg\",
${katex_font_routes}    };
    return kPaths;
}

} // namespace aila::server
")
