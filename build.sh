#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "Compiling shaders..."
for f in shaders/*.rgen shaders/*.rmiss shaders/*.rint shaders/*.rahit shaders/*.rchit; do
    echo "  $f -> $f.spv"
    glslangValidator --target-env vulkan1.2 -S "$(echo "$f" | sed 's/.*\.\(r[a-z]*\)$/\1/')" -o "$f.spv" "$f"
done

echo "Compiling C..."
gcc -O2 -Wall -o hit_attrib_test main.c -lvulkan -lm
echo "Done. Run: ./hit_attrib_test"
echo "  or: ./hit_attrib_test --small    (fewer stages, monolithic mode)"
