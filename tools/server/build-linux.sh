#!/usr/bin/env bash
# Build the Linux AilaWorker (oneAPI) and AilaServer (GCC/Clang) with matching
# build identities. Run with the oneAPI compiler environment already sourced.
#
# Usage: tools/server/build-linux.sh <aila-build-dir> [server-build-dir] [deps-prefix]
#   aila-build-dir    an existing configured Aila build (e.g. build-dg2)
#   server-build-dir  default: <aila-build-dir>/../build-server
#   deps-prefix       default: <repo>/../build-server-deps/prefix
#                     (create it with tools/server/dependencies-linux.sh)
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
aila_build=${1:?usage: build-linux.sh <aila-build-dir> [server-build-dir] [deps-prefix]}
aila_build=$(cd -- "$aila_build" && pwd)
server_build=${2:-"$aila_build/../build-server"}
deps_prefix=${3:-"$repo_root/../build-server-deps/prefix"}
jobs=${JOBS:-4}

if [[ ! -d $deps_prefix/lib/cmake/Drogon ]]; then
    echo "Missing Drogon/Trantor in $deps_prefix; run tools/server/dependencies-linux.sh first" >&2
    exit 1
fi

# Same derivation as the top-level CMakeLists.txt AILA_BUILD_ID.
version=$(tr -d '[:space:]' <"$repo_root/VERSION.txt")
abi=$(sed -nE 's/^set\(AILA_PUBLIC_ABI_VERSION "([0-9]+)"\)/\1/p' "$repo_root/CMakeLists.txt")
revision=$(git -C "$repo_root" rev-parse HEAD)
build_id="aila-$version-abi$abi-$revision"

cmake "$aila_build" >/dev/null
cmake --build "$aila_build" --target AilaWorker --parallel "$jobs"
if ! grep -qaF "$build_id" "$aila_build/AilaWorker"; then
    echo "AilaWorker does not carry build identity $build_id" >&2
    exit 1
fi

cmake -S "$script_dir" -B "$server_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_PREFIX_PATH=$(cd -- "$deps_prefix" && pwd)" \
    "-DAILA_WORKER_BUILD_ID=$build_id" >/dev/null
cmake --build "$server_build" --parallel "$jobs"

echo "AilaServer: $(cd -- "$server_build" && pwd)/AilaServer"
echo "AilaWorker: $aila_build/AilaWorker"
echo "Build identity: $build_id"
