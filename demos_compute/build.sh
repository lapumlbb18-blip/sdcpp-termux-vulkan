#!/data/data/com.termux/files/usr/bin/bash
# Build de los demos compute — Test 01 (matmul)
set -e
cd "$(dirname "$0")"
glslc -O --target-env=vulkan1.1 matmul.comp      -o matmul.comp.spv
glslc -O --target-env=vulkan1.1 matmul_f16.comp  -o matmul_f16.comp.spv
glslc -O --target-env=vulkan1.1 matmul_f16io.comp -o matmul_f16io.comp.spv
glslc -O --target-env=vulkan1.1 alucap_f32.comp   -o alucap_f32.comp.spv
glslc -O --target-env=vulkan1.1 alucap_f16.comp   -o alucap_f16.comp.spv
glslc -O --target-env=vulkan1.1 raymarch.comp    -o raymarch.comp.spv
glslc -O --target-env=vulkan1.1 conv_im2col.comp -o conv_im2col.comp.spv
glslc -O --target-env=vulkan1.1 conv_matmul.comp -o conv_matmul.comp.spv
glslc -O --target-env=vulkan1.1 conv_direct.comp -o conv_direct.comp.spv
glslc -O --target-env=vulkan1.1 conv_direct2.comp -o conv_direct2.comp.spv
glslc -O --target-env=vulkan1.1 conv_direct3.comp -o conv_direct3.comp.spv
glslc -O --target-env=vulkan1.1 inst.vert -o inst.vert.spv
glslc -O --target-env=vulkan1.1 inst.frag -o inst.frag.spv
glslc -O --target-env=vulkan1.1 fg_scene.vert -o fg_scene.vert.spv
glslc -O --target-env=vulkan1.1 fg_lerp.vert  -o fg_lerp.vert.spv
glslc -O --target-env=vulkan1.1 fg_lerp.frag  -o fg_lerp.frag.spv
glslc -O --target-env=vulkan1.1 state.vert -o state.vert.spv
glslc -O --target-env=vulkan1.1 state.frag -o state.frag.spv
clang++ -O3 -std=c++17 -pthread matmul.cpp -o matmul -lvulkan
clang++ -O3 -std=c++17 -pthread alupeak.cpp -o alupeak -lvulkan
clang++ -O3 -std=c++17 -pthread raymarch.cpp -o raymarch -lvulkan
clang++ -O3 -std=c++17 -pthread convbench.cpp -o convbench -lvulkan
clang++ -O3 -std=c++17 -pthread instbench.cpp -o instbench -lvulkan
clang++ -O3 -std=c++17 -pthread framegen.cpp -o framegen -lvulkan
clang++ -O3 -std=c++17 -pthread statebench.cpp -o statebench -lvulkan
clang -O2 gles_probe.c -o gles_probe -lEGL -lGLESv2
clang -O2 pbr_demo.c -o pbr_demo -lEGL -lGLESv2 -lm
echo "build OK: ./matmul · ./alupeak · ./raymarch · ./convbench · ./instbench · ./framegen · ./statebench · ./gles_probe · ./pbr_demo"
