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

# Does this libnpu_g6 tell the TPU address of a buffer? Then missing experts go from the storage straight into the TPU's memory.
if grep -q 'unsigned long long va' "$C/include/npu_g6.h"; then CF="$CF -DG6_HAS_ADDRESS"; fi

E=(q4eng q4w8 q4fl q4ctx q4npool q4npu q4pick q4pexp q4draft q4prompt q4sess q4sw q4head q4k q4rows q4w q4x qtok qchat qjson cJSON)
P=()
for s in "${E[@]}"; do
  clang $CF -DQ4_HAS_NPOOL -DNPOOL_DEFAULT_DIR='"model/npool"' -I"$C/include" -Isrc -c -o "$O/$s.o" "src/$s.c" & P+=($!)
done
for p in "${P[@]}"; do wait "$p"; done
clang $CF -DWEBUI="\"$PWD/src/webui.html\"" -I"$C/include" -Isrc -o "$O/q4serve" \
  src/q4serve.c $(printf "$O/%s.o " "${E[@]}") -L"$C" -lnpu_g6 -lm -ldl -lpthread

clang -O2 -Wall -o "$O/guard" src/guard.c
clang -O2 -Wall -o "$O/uclamp_exec" src/uclamp_exec.c
clang -O3 -march=armv8-a+crc -Wall -o "$O/q4x_to_ft" tools/q4x_to_ft.c -lpthread

rm -f "$O"/*.o
echo "Built: $O/q4serve, $O/guard, $O/uclamp_exec, $O/q4x_to_ft"
