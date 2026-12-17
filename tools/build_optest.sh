#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Build a single backend, keeping JIT packages and inventories platform-local.
set -euo pipefail
cd "$(dirname "$0")/.."
platform="${1:?Expected a FlagDNN platform}"
python="${FLAGDNN_CODEGEN_PYTHON:-$(command -v python3)}"
jobs="${FLAGDNN_BUILD_JOBS:-8}"
jit_src="${LIBTRITON_JIT_ROOT:-$PWD/../libtriton_jit}"
jit_build="$PWD/build/optest-jit-$platform"
prefix="$jit_build/install"
jit_args=()
args=()

case "$platform" in
  nvidia)
    backend=CUDA
    cuda="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
    cudnn="${CUDNN_ROOT:-$PWD/build/optest-deps/nvidia/cudnn}"
    frontend="${CUDNN_FRONTEND_INCLUDE_DIR:-$PWD/build/optest-deps/include}"
    if [[ ! -x "$cuda/bin/nvcc" || ! -f "$cudnn/lib/libcudnn_ext.so.9" ||
          ! -f "$frontend/cudnn_frontend.h" ]]; then
      echo "Expected nvcc, cuDNN 9 with cudnn_ext and cuDNN Frontend" >&2
      exit 1
    fi
    export PATH="$cuda/bin:$PATH" CUDACXX="$cuda/bin/nvcc"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
    export LD_LIBRARY_PATH="$cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    jit_args+=(-DCUDAToolkit_ROOT="$cuda" -DCUDA_TOOLKIT_ROOT_DIR="$cuda"
               -DCMAKE_CUDA_ARCHITECTURES=90)
    args+=("${jit_args[@]}" -DCUDNN_ROOT="$cudnn"
           -DCUDNN_FRONTEND_INCLUDE_DIR="$frontend")
    ;;
  hygon)
    backend=HCU
    export CMAKE_PREFIX_PATH="${DTK_HOME:-/opt/dtk}${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    jit_args+=(-DCMAKE_PROJECT_TritonJIT_INCLUDE="$PWD/cmake/OptestHygon.cmake")
    ;;
  iluvatar)
    backend=IX
    corex="${COREX_HOME:-/usr/local/corex}"
    export LIBRARY_PATH="$corex/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$corex/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    jit_args+=(-DCMAKE_CXX_COMPILER="$corex/bin/clang++"
               -DCMAKE_CUDA_COMPILER="$corex/bin/clang++"
               -DCMAKE_CUDA_ARCHITECTURES=ivcore11)
    args+=(-DFLAGDNN_ILUVATAR_COREX_ROOT="$corex")
    ;;
  mthreads)
    backend=MUSA
    export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
    export PATH="$MUSA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$MUSA_HOME/lib:$MUSA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    jit_args+=(-DMUSA_HOME="$MUSA_HOME")
    args+=(-DFLAGDNN_MTHREADS_MUSA_ROOT="$MUSA_HOME")
    ;;
  thead)
    backend=CUDA
    sdk="${PPU_SDK_ROOT:-/usr/local/PPU_SDK}"
    export CUDA_HOME="$sdk/CUDA_SDK" PATH="$sdk/CUDA_SDK/bin:$sdk/bin:$PATH"
    jit_args+=(-DCUDAToolkit_ROOT="$CUDA_HOME" -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME"
               -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc")
    args+=(-DFLAGDNN_THEAD_PPU_SDK_ROOT="$sdk")
    ;;
  ascend)
    backend=NPU
    export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
    # The Ascend compiler probes Python in isolated mode (-I). Keep the
    # image's selected FlagTree and torch packages visible in that mode.
    triton_root="$("$python" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("triton").origin).parent.parent)')"
    if ! "$python" -I -c 'import importlib.util, pathlib, sys
spec = importlib.util.find_spec("triton")
sys.exit(not spec or pathlib.Path(spec.origin).parent.parent != pathlib.Path(sys.argv[1]))' "$triton_root"; then
      venv="$PWD/build/optest-python-ascend"
      "$python" -m venv --without-pip "$venv"
      purelib="$("$venv/bin/python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
      printf '%s\n' "$triton_root" "$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" > "$purelib/flagdnn.pth"
      python="$venv/bin/python"
    fi
    args+=(-DCANN_ROOT="$ASCEND_TOOLKIT_HOME")
    ;;
  *) echo "Unsupported FlagDNN platform: $platform" >&2; exit 2 ;;
esac

# DTK 26.10 and CANN 9.2 deprecate runtime APIs still used by these
# backends. Retain the warnings and keep all other warnings fatal.
if [[ "$platform" == hygon || "$platform" == ascend ]]; then
  args+=("-DCMAKE_CXX_FLAGS=${CXXFLAGS:-} -Wno-error=deprecated-declarations")
fi

torch_lib="$("$python" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')"
# Match the embedded interpreter to the build Python, including uv images
# that also ship a different system libpython with the same SONAME.
python_lib="$("$python" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
export LD_LIBRARY_PATH="$python_lib:$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -z "${TritonJIT_DIR:-}" ]]; then
  cmake -S "$jit_src" -B "$jit_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBACKEND="$backend" -DTRITON_JIT_BUILD_OPERATORS=OFF -DBUILD_TESTING=OFF \
    -DPython_EXECUTABLE="$python" -Dpybind11_DIR="$("$python" -m pybind11 --cmakedir)" \
    -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib "${jit_args[@]}"
  cmake --build "$jit_build" --parallel "$jobs"
  cmake --install "$jit_build"
  TritonJIT_DIR="$prefix/lib/cmake/TritonJIT"
  export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
  if [[ "$platform" == ascend ]]; then
    args+=(-DFLAGDNN_TRITON_JIT_STANDALONE_COMPILER="$prefix/share/triton_jit/scripts/standalone_compile.py")
  fi
  args+=(-Dfmt_DIR="$jit_build/_deps/fmt-build" -DCMAKE_MODULE_PATH="$jit_src/cmake")
fi
case "$platform" in
  hygon|iluvatar|mthreads) args+=("-DFLAGDNN_${platform^^}_TRITON_JIT_DIR=$TritonJIT_DIR") ;;
  thead)
    root="$jit_src"
    if [[ "$TritonJIT_DIR" == */cmake/TritonJIT ]]; then
      root="$(cd "$TritonJIT_DIR/../../.." && pwd)"
    fi
    args+=(-DFLAGDNN_THEAD_TRITON_JIT_ROOT="$root")
    ;;
  *) args+=(-DTritonJIT_DIR="$TritonJIT_DIR") ;;
esac
bash tools/build.sh --backends "$platform" --build-dir "build/$platform" --tests --benchmarks \
  --python "$python" --jobs "$jobs" -- "${args[@]}"
"$python" tools/optest_inventory.py "$platform"
if [[ -n "${GITHUB_ENV:-}" ]]; then
  # A runner image may already contain another libflagdnn with this SONAME.
  build="$PWD/build/$platform"
  printf 'LD_LIBRARY_PATH=%s\n' "$build/src:$build/backends/$platform:$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
fi
