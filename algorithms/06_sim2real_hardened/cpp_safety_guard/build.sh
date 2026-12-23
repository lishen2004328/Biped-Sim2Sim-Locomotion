#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[Build] Compiling C++17 SafetyGuard shared library & unit tests in $DIR"

g++ -O3 -std=c++17 -Wall -Wextra -Werror -shared -fPIC \
    "$DIR/safety_guard.cpp" -o "$DIR/libsafety_guard.so"

g++ -O3 -std=c++17 -Wall -Wextra -Werror \
    "$DIR/safety_guard.cpp" "$DIR/safety_guard_test.cpp" -o "$DIR/safety_guard_test"

echo "[Test] Running C++ unit tests..."
"$DIR/safety_guard_test"
