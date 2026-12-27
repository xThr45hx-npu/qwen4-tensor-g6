#!/data/data/com.termux/files/usr/bin/bash
# build.sh : Build native C Qwen4-35B-A3B Tensor G6 NPU engine (q4serve, guard, uclamp_exec, q4x_to_ft)
# Requires libnpu_g6 from https://github.com/xThr45hx-npu/pixel-tensor-npu (set G6_CORE=/path/to/core if not sibling)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
O=${OUT:-build}
mkdir -p "$O"

if [ -n "${G6_CORE:-}" ]; then
  C="$G6_CORE"
elif [ -d "../pixel-tensor-npu/core" ]; then
  C="$(cd ../pixel-tensor-npu/core && pwd)"
elif [ -d "../Tensor_G6_runtime/core" ]; then
  C="$(cd ../Tensor_G6_runtime/core && pwd)"
else
  echo "Error: set G6_CORE=/path/to/pixel-tensor-npu/core (clone https://github.com/xThr45hx-npu/pixel-tensor-npu)" >&2
  exit 1
fi

CF="-O3 -g -fno-omit-frame-pointer -march=armv8.7-a+i8mm+bf16+fp16+crc -D_GNU_SOURCE -Wno-macro-redefined -Wall -Wextra -Wno-misleading-indentation -Wno-missing-field-initializers"

for s in q4draft q4prompt q4sess q4sw q4head q4k q4rows q4w q4x qtok qchat qjson; do
  clang $CF -c -o "$O/$s.o" "src/$s.c" &
done
clang $CF -DQ4_HAS_NPOOL -DNPOOL_DEFAULT_DIR="\"model/npool\"" -I"$C/include" -c -o "$O/q4ctx.o" src/q4ctx.c &
clang $CF -DQ4_HAS_NPOOL -DNPOOL_DEFAULT_DIR="\"model/npool\"" -I"$C/include" -c -o "$O/q4eng.o" src/q4eng.c &
clang $CF -I"$C/include" -c -o "$O/q4npool.o" src/q4npool.c &
clang $CF -I"$C/include" -c -o "$O/q4npu.o" src/q4npu.c &
wait

E="$O/q4eng.o $O/q4draft.o $O/q4prompt.o $O/q4rows.o $O/q4x.o $O/q4w.o $O/q4k.o"
clang $CF -DWEBUI="\"$PWD/src/webui.html\"" -I"$C/include" -o "$O/q4serve" \
  src/q4serve.c src/cJSON.c $E "$O/q4ctx.o" "$O/q4npool.o" "$O/q4sess.o" "$O/q4npu.o" \
  "$O/q4head.o" "$O/q4sw.o" "$O/qtok.o" "$O/qchat.o" "$O/qjson.o" \
  -L"$C" -lnpu_g6 -lm -lpthread

clang -O2 -Wall -o "$O/guard" src/guard.c
clang -O2 -Wall -o "$O/uclamp_exec" src/uclamp_exec.c
clang -O3 -march=armv8-a+crc -Wall -o "$O/q4x_to_ft" tools/q4x_to_ft.c -lpthread

rm -f "$O"/*.o
echo "Built: $O/q4serve, $O/guard, $O/uclamp_exec, $O/q4x_to_ft"
