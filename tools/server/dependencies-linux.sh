#!/usr/bin/env bash
# Build the pinned, patched Drogon/Trantor stack for AilaServer on Linux.
# JsonCpp, zlib and libuuid come from the system package manager.
# Usage: tools/server/dependencies-linux.sh [dependency-root] [parallelism]
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
root=${1:-"$repo_root/../build-server-deps"}
jobs=${2:-4}
mkdir -p "$root"/{downloads,sources,logs}
root=$(cd -- "$root" && pwd)
prefix="$root/prefix"

fetch() {
    local name=$1 version=$2 sha512=$3
    local archive="$root/downloads/$name-$version.tar.gz"
    local source="$root/sources/$name"
    if [[ ! -f $archive ]]; then
        curl --fail --location --retry 2 --output "$archive.part" \
            "https://github.com/an-tao/$name/archive/v$version.tar.gz"
        mv "$archive.part" "$archive"
    fi
    echo "$sha512  $archive" | sha512sum --check --quiet
    if [[ ! -f $source/CMakeLists.txt ]]; then
        mkdir -p "$source"
        tar -xzf "$archive" -C "$source" --strip-components=1
        git -C "$source" init --quiet --initial-branch=aila-server-dependency
    fi
}

apply_patch() {
    local source=$1 patch=$2
    if git -C "$source" apply --reverse --check "$patch" 2>/dev/null; then
        return
    fi
    git -C "$source" apply "$patch"
    git -C "$source" apply --reverse --check "$patch"
}

fetch trantor 1.5.24 a875e5bf8c8d871d1a3ddeeb79891773eed4f13772aa8c09ce6bdd60fa7af621eed6986935c0b70b58e790618934ca82a7ebd4ba5faf2b534b8ecb6f74d6bad1
fetch drogon 1.9.11 ce61c65281bde0246e96c3558cf635241adbcab514d6a71e8267201340f577af26b1cbc69fa48652d655971122a66c70db75d1a4c034384ba0716fccf7ad9584
apply_patch "$root/sources/trantor" "$script_dir/trantor-pending-bytes.patch"
apply_patch "$root/sources/trantor" "$script_dir/trantor-channel-interest.patch"
apply_patch "$root/sources/drogon" "$repo_root/tools/http-probe/drogon-windows-listener-callbacks.patch"

common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    "-DCMAKE_INSTALL_PREFIX=$prefix" "-DCMAKE_PREFIX_PATH=$prefix"
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_DOC=OFF
    -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON -DCMAKE_DISABLE_FIND_PACKAGE_Botan=ON
    -DCMAKE_DISABLE_FIND_PACKAGE_Doxygen=ON)

cmake -S "$root/sources/trantor" -B "$root/build-trantor" "${common[@]}" \
    -DBUILD_C-ARES=OFF -DTRANTOR_USE_TLS= >"$root/logs/configure-trantor.txt"
cmake --build "$root/build-trantor" --parallel "$jobs" >"$root/logs/build-trantor.txt"
cmake --install "$root/build-trantor" >"$root/logs/install-trantor.txt"

cmake -S "$root/sources/drogon" -B "$root/build-drogon" "${common[@]}" \
    -DUSE_SUBMODULE=OFF -DBUILD_CTL=OFF -DBUILD_EXAMPLES=OFF -DBUILD_ORM=OFF \
    -DBUILD_BROTLI=OFF -DBUILD_YAML_CONFIG=OFF -DUSE_COROUTINE=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_Brotli=ON >"$root/logs/configure-drogon.txt"
cmake --build "$root/build-drogon" --parallel "$jobs" >"$root/logs/build-drogon.txt"
cmake --install "$root/build-drogon" >"$root/logs/install-drogon.txt"

echo "CMAKE_PREFIX_PATH=$prefix"
