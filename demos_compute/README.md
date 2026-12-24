# demos_compute — Suite de pruebas GPU puro (Mali-G57 / Termux)

**Fecha:** 2026-12-21 · **Contexto:** `docs/development/sesion_clave.md` §15-§17
**Objetivo:** revelar qué puede y qué no puede la GPU *fuera* del pipeline de
difusión — confirmando/refutando H11 (el cuello son los kernels de conv, no la
GPU). Todo headless, sin ventana (ver §1.4).

**Toolchain (ya instalada):** `glslc` (shaderc 2026.5) · `glslangValidator` 16.7 ·
`spirv-dis`/`spirv-tools` · `vulkaninfo` (vulkan-tools 1.4.372) ·
`vulkan-headers` 1.4.372 · `glfw` (x11, por si acaso) ·
disponibles: `spirv-cross`, `clvk` (OpenCL-on-Vulkan), `mangohud`.

---

## Test 1 — Reconocimiento: `vulkaninfo` (✅ hecho)

Salida completa: `vulkaninfo_full.txt` (29 KB). Datos duros:

### 1.1 Identidad
- `apiVersion = 1.1.177` · `driverVersion = 32.1.0` (v1.r32p1)
- `Mali-G57 MC2`, `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`
- **1 familia de colas, 2 colas**, GRAPHICS|COMPUTE|TRANSFER,
  `timestampValidBits = 64` → **timestamps GPU disponibles y sin usar**

### 1.2 Features expuestos que NO hemos usado (tesoro para los tests)

| Feature | Estado | Implicación |
|---|---|---|
| **`shaderFloat16`** | ✅ true | FP16 nativo en shaders (el probe decía `fp16: 1`) |
| **`shaderInt8` / `shaderInt16`** | ✅ true | ALU entera 8/16-bit (⚠️ pero *sin* int-dot: H) |
| **Subgroups** | `maxComputeWorkgroupSubgroups=32`, `computeFullSubgroups=true`, `shaderSubgroupExtendedTypes`, `subgroupSizeControl` | reducciones/barriers en warp; **ggml no los usa** |
| **`bufferDeviceAddress`** + `VK_KHR_buffer_device_address` | ✅ | punteros en shader; sin usar |
| **Descriptor indexing completo** | non-uniform, update-after-bind, partially-bound, runtimeDescriptorArray | bindless; sin usar |
| **`timelineSemaphore`** | ✅ | sincronía fina para async (relaciona con DISABLE_ASYNC) |
| **`vulkanMemoryModel` (+deviceScope +A/V chains)** | ✅ | modelo de memoria completo — **raro en móvil** |
| **`geometryShader` / `tessellationShader`** | ✅ true | pipelines de malla completos |
| **`transformFeedback`** | ✅ | raster→buffer sin readback |
| **`drawIndirectFirstInstance`** | ✅ | **GPU-driven rendering / instancing** (test 05) |
| **`imagelessFramebuffer`**, `indexTypeUint8` | ✅ | optimizaciones de raster |
| **`inlineUniformBlock`**, `scalarBlockLayout` | ✅ | push-data y layouts SPIR-V relajados |
| **`fragmentDensityMap`** (+dynamic/deferred) | ✅ | variable-rate shading; sin usar |
| **ASTC_LDR + ASTC_HDR + ETC2** | ✅ | formatos de textura móviles |
| **`samplerAnisotropy`**, `maxSamplerLodBias=255` | ✅ | filtrado de texturas potente |

### 1.3 Memoria y límites
- **1 solo heap: 7.53 GiB** = DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT
  → **UMA real**: cero copias staging (host write = device visible).
- `maxComputeSharedMemorySize = 32 KB` · workgroup = **512 invocations**
- `maxStorageBufferRange = 256 MB` · `maxPushConstantsSize = 256 B`
- `maxUniformBufferRange = 64 KB` · `maxBoundDescriptorSets = 4`
- `maxImageDimension2D/3D = 16384` · `maxColorAttachments = 8`

### 1.4 Restricción crítica para la suite
- **`present support = false`** (sin ventana/swapchain en Termux headless)
  → todos los demos renderizan **a imagen/buffer y hacen readback**;
  "frame generation" y "FSR" se miden como pipelines imagen→imagen offline.
  `VK_KHR_surface` existe pero sin present.

### 1.6 Display para raster: termux-x11 + virpipe (✅ medido)

- `termux-x11` corriendo (`DISPLAY=:0`, pantalla 720×1324).
- Server `virgl_test_server_android` lanzado → **`GALLIUM_DRIVER=virpipe`
  acelera en el Mali-G57 real** (`Device: virgl (Mali-G57 MC2), Accelerated: yes`).
- **Dos vías de GL medidas:**

| Vía | Renderer | GL core | GLES | Compute | Uso |
|---|---|---|---|---|---|
| `GALLIUM_DRIVER=virpipe` | **virgl (Mali-G57)** ✓HW | 2.1 compat | **3.1** | **✅ verificado** (dispatch+readback OK) | raster/compute **reales** |
| default | llvmpipe (LLVM 21.1.8) | **4.6** | **3.2** | ✅ | software: features completas (4.3/4.6) sin acelerar |

- `MESA_GL_VERSION_OVERRIDE=4.3` solo cambia el *string* (no añade funcionalidad).
- Extensions clave expuestas por virpipe: `shader_image_load_store`,
  `shader_storage_buffer_object`, `instanced_arrays`, `vertex_attrib_binding`,
  `texture_storage`, `framebuffer_sRGB`, `texture_float`, `gpu_shader5`.
- **Decisión de la suite:** tests de raster/compute en **virpipe** (Mali real);
  features GL 4.x (si algún test las exige) en llvmpipe con nota "software".

### 1.5 Qué NO tenemos
- Vulkan 1.2/1.3 core (somos 1.1; los features 1.2 llegan vía KHR ext ✓)
- Sin `VK_EXT_device_fault` ni `VK_EXT_debug_utils` (ya sabido: WARNING ggml)
- Sin int-dot (H del probe) — el matmul FP16 será el juez de H11

---

## Plan de tests (por orden)

| # | Demo | Tipo | Qué mide | Hipótesis |
|---|---|---|---|---|
| 00 | `vulkaninfo` | reconocimiento | ✅ hecho arriba | — |
| 01 | **matmul** FP16/FP32 | compute puro | GFLOP/s GPU vs CPU (1/8 hilos) | ALU-bound: GPU debe ganar → H11 |
| 02 | **PBR** (raster: meshes, PBR metal-rough, luces) | raster+fragment | fps headless 512²/1024² | Mali raster vs compute |
| 02b | **PBR-fake** (iluminación precalculada/baked, sin BRDF) | raster barato | coste realista de "juego móvil" | — |
| 03 | **ray marching** (SDF + sombras + AO) | compute ALU | ms/px a 64/128/256 iter | ALU-bound puro → confirma H11 |
| 04 | **VAE-compute** (conv 3×3 estilo decode VAE) | compute memoria | ms — im2col vs direct en shader propio | reproduce H20 fuera de ggml |
| 05 | **GPU instancing** (indirect draw, 1k-100k instances) | raster | draw time vs CPU submit | `drawIndirectFirstInstance` |
| 06 | **frame generation** (interpolar 2→4 frames, motion vector simple) | compute | ms/frame extra | factible offline |
| 07 | ~~FSR 1~~ **descartado por el usuario** (2026-12-23): "solo el 06 y el 09" | — | — | — |
| 08 | ~~FSR 2.1~~ **descartado por el usuario** (2026-12-23) | — | — | — |
| 09 | **VAO / state-change** cost (bind/pipeline switches) | raster | overhead de estado | — |

### Criterios comunes
- [ ] Compila con `glslc -O` → SPIR-V embebido; C++ single-file por demo
- [ ] Timing **GPU con timestamps** (`timestampValidBits=64`, sin usar hasta ahora)
  + wall-clock; n≥3 corridas con intervalo térmico
- [ ] Frecuencias CPU/GPU anotadas por corrida
- [ ] Veredicto H11 escrito en `sesion_clave.md` §18 (o nueva sección)

### Comandos base
```sh
# compilar shader
glslc -O -fshader-stage=compute shader.comp -o shader.comp.spv
# vulkaninfo (ya guardado)
vulkaninfo > vulkaninfo_full.txt
# build demo (por definir en build.sh de esta carpeta)
```

## Resultados

### Test 01 — matmul (`matmul.cpp`, shaders 32×16=512 hilos, k-tile 32)

**Iteraciones de depuración (lecciones):**
- **v1** (32×32=1024 hilos): **excedía `maxComputeWorkGroupInvocations=512`**
  y el driver lo aceptó igual (no conforme) → 5-6 GFLOP/s, descartado.
- **v2** (512 hilos): bug de dispatch (`N/32,N/32` cubría solo la mitad de C)
  → GFLOP/s aparentes 14.4, **falsos** (media obra contada como obra completa).
- **v3** (corregido, verificación 0.00e+00) → números válidos:

| | GPU (ts) | CPU 1 hilo | CPU 8 hilos | GPU/1t | **GPU/8t** |
|---|---|---|---|---|---|
| FP32 N=1024 | **5.72 GFLOP/s** (375 ms) | 4.76 (452 ms) | 10.76 (199 ms) | 1.20× | **0.53×** |
| FP32 N=2048 | **7.26 GFLOP/s** (2365 ms) | 5.52 (3111 ms) | 7.31 (2349 ms) | 1.32× | **0.99×** |
| FP16 N=1024 | 5.65 GFLOP/s (380 ms) | 5.42 | 10.37 | 1.04× | 0.54× |
| FP16 N=2048 | 5.33 GFLOP/s (3223 ms) | 5.67 | 7.33 | 0.94× | 0.73× |

- **FP16 no aporta** (≈ FP32): las conversiones f32↔f16 por load anulan
  cualquier ganancia; sin int-dot (H) no hay atajo entero tampoco.
  (Verificación FP16: error 3.5-4.6e-3 = redondeo de inputs a f16, esperado.)
- **Overhead fijo ≈ 12 ms/dispatch** (N=256: 12.5 ms casi todo overhead);
  a N≥1024 wall ≈ timestamps (overhead ~1 ms, despreciable).
- `timestampPeriod = 76.92 ns/tick` (reloj timestamps ≈ 13 MHz) — timestamps
  GPU funcionando, **primera vez usados en la sesión**.
- ⚠️ Sin acceso a `/sys/class/devfreq` → reloj GPU no verificable.
- Cores CPU bajaron a 919 MHz-1.5 GHz durante corridas (térmica).

**Veredicto Test 01:** el GPU con matmul limpio queda **≈ 1-1.3× un hilo de
CPU y empata/pierde con los 8 hilos (0.53-0.99×)** → soporta H11: la GPU
Mali usable ≈ CPU; la difusión Vulkan pierde ×2.6 porque el camino de conv
(im2col + tráfico + overhead) es aún peor que matmul para ella.

---

### Test 01b — Pico ALU y FP16 real (decisión de diseño) — ✅ hecho

Tres piezas nuevas: `matmul.cpp` ahora **habilita `VK_KHR_shader_float16_int8`
+ `storageBuffer16BitAccess` en el device** (antes no: los shaders f16
corrían en camino indefinido → el test FP16 original no medía nada), shader
`matmul_f16io.comp` (I/O y ALU en f16) y `alupeak.cpp` + `alucap_f32/f16.comp`
(micro-test de pico: 16 cadenas de FMA en registros, sin memoria compartida).

**Pico ALU puro (3 réplicas estables):**

| | GFLOP/s |
|---|---|
| ALU FP32 | **114.15** (±0.05) |
| ALU FP16 | **114.03** (±0.05) → **×1.00** |

Verificado: el SPIR-V f16 contiene `OpFMul %half` reales y el feature está
habilitado → **el driver no ejecuta FP16 a doble velocidad** (no empaqueta
half2). Linealidad en `iters` comprobada (5.35→53.8→492.6 ms ×10) → el
bucle es trabajo real, no optimizado.

**matmul con FP16 real (misma prueba de antes, ahora correcta):**

| N | FP32 | F16 ALU / IO f32 | F16 ALU + IO f16 | vs FP32 |
|---|---|---|---|---|
| 1024 | **7.10** | 5.57 | 5.92 | **×0.78-0.83** ❌ |
| 2048 | **6.40** | 5.17 | 5.60 | **×0.81-0.87** ❌ |

Verificación numérica correcta en f16 (err 1.2e-2 a 3.3e-2 = cuantización
esperada de 10 bits; f16 ALU con IO f32 = 3.5e-3).

**H32 — FP16 e INT8 no son palancas en este dispositivo; el techo está en
la calidad de kernel (pico ×16 sobre lo actual):**

- **FP16 = ×1.0 en pico y ×0.8 en matmul** → descartado (incluso con el
  feature habilitado y SPIR-V verificado).
- **INT8 dot = ext `shader_integer_dot_product` AUSENTE** (confirmado en
  `vulkaninfo_full.txt`) → descartado de nuevo.
- **La revelación:** el pico de la GPU es **114 GFLOP/s** pero los kernels
  reales corren a **6.4-7.3** → **solo el 6% del pico**. El problema no es
  el hardware ni la precisión: es **latencia/occupancy/barreras** de los
  kernels (matmul tiled con 2 barreras por tile y cadenas de acumulación
  serializadas).
- **Implicación para la estimación de rendimiento (ver sesion_clave §26):**
  las palancas "usar FP16/INT8 del driver" valen ×1; la palanca real es
  **escribir kernels mejores**: techo teórico ×16 (114/7), realista ×3-5
  si un GEMM/conv rinde 25-50 GFLOP/s (consistente con el ×11.8 que ncnn
  consiguió en upscale con buenos kernels, H11).

---

### Test 02 — PBR raster vs PBR-fake (GLES 3.1, virpipe) — ✅ hecho

`pbr_demo.c` (EGL pbuffer + FBO offscreen, timer wall-clock): rejilla 5×5
esferas metal-rough + suelo, 1 direccional + 3 puntuales, GGX Cook-Torrance
+ tonemap (modo `pbr`) vs lambert plano 1 luz (modo `fake`). 60 frames
medidos tras 10 de warmup; verificación de píxel central + PPM guardado.

| Config | 🟢 GPU virpipe (Mali) | 🔴 CPU llvmpipe | **Speedup** |
|---|---|---|---|
| PBR 512² | **3.02 ms → 330.6 FPS** | 116.90 ms → 8.6 FPS | **38.7×** |
| PBR 1024² | **2.39 ms → 418.5 FPS** | 273.48 ms → 3.7 FPS | **114×** |
| fake 512² | **1.26 ms → 793.6 FPS** | 68.12 ms → 14.7 FPS | **54×** |
| fake 1024² | **2.09 ms → 478.4 FPS** | 126.50 ms → 7.9 FPS | **60×** |

Imágenes: `pbr_512.png`, `pbr_1024.png`, `fake_512.png`, `fake_1024.png`
(verificadas: specular/luces/tonemap en PBR; lambert plano en fake).

**H26 — La rasterización SÍ es fuerza de la GPU (×39-114 vs CPU software):**
- Contraste con H25 (compute = GPU≈CPU): **raster = GPU golea; compute = GPU
  empata**. El Mali rasteriza de maravilla incluso por el protocolo virgl;
  el cuello de la difusión es el *compute* (conv/kernels), no "la GPU".
- Coste del BRDF real vs shading fake: solo **×1.3-2.4** en GPU.
- A/B Ry-dit `demo_gpu_instancing` (50k partículas): llvmpipe 4-5 FPS vs
  virpipe 39-53 FPS = ×10 (confirmación independiente).
- Caveat: wall-clock por virpipelinig (el server puede ir por detrás); los
  números GPU son *throughput* optimista, pero ×40+ es inequívoco.

**Gotchas descubiertos (reproducidos):**
1. **`glGetQueryObjectui64vEXT` (GL_EXT_disjoint_timer_query) puede girar
   para siempre en virgl** → 6 h atascado la primera vez + 30 s+ la segunda.
   Fix: wall-clock por defecto, `PBR_TIMER=1` para forzar el query.
2. **`eglInitialize` intermitente (EGL_NOT_INITIALIZED 0x3001)** → regla:
   reiniciar `virgl_test_server_android` antes de cada corrida + retry.
3. **stdout bufferizado esconde el progreso** → `setvbuf(_IONBF)` + prints
   por fase (con eso se localizó el atasco en 20 s).
4. `pkill -f <patrón>` **se mata a sí mismo** si el patrón está en la propia
   línea de comando del shell.
5. Para demos SDL/GLX en virpipe: `MESA_GL_VERSION_OVERRIDE=4.3
   MESA_GLSL_VERSION_OVERRIDE=430` si no, `GLXBadFBConfig` (virpipe = GLX
   compat 2.1).

---

### Test 03 — Ray marching SDF (compute ALU-bound) — ✅ hecho

`raymarch.comp` + `raymarch.cpp`:1 píxel/invocación (workgroup 8×8),
escena SDF (suelo + 2 esferas + 2 cajas + toro), **sombras suaves (32
pasos) + AO (5 taps) + normal por diferencias**, push constant `steps`
(64/128/256). Salida float RGBA → PPM. Referencia CPU réplica exacta del
shader (verificación = comparación píxel a píxel).

| steps (512²) | GPU (ts) | CPU 1 hilo | CPU 8 hilos | **GPU/1t** | **GPU/8t** | verificación |
|---|---|---|---|---|---|---|
| 64 | 24.00 ms | 367.78 ms | 112.28 ms | **15.3×** | **4.7×** | mean 0.0000 ✓ |
| 128 | 17.09 ms | 368.69 ms | 110.43 ms | **21.6×** | **6.5×** | mean 0.0000 ✓ |
| 256 | 18.94 ms | 412.74 ms | 123.83 ms | **21.8×** | **6.5×** | mean 0.0000 ✓ |

Smoke128²/64: GPU 2.73 ms vs CPU 40.56 ms = 14.8×. Imagen:
`raymarch_512.png` (verificada: sombras suaves, AO, checkerboard, cielo).

**H27 — El compute de la GPU ES fuerte... en ALU puro (×15-22):**
- **Contraste clave con H25** (matmul = 1-1.3× CPU): el mismo GPU gana
  **×15-22** en ray marching. ¿Por qué? Ray marching = trabajo SIMT puro
  por píxel: **sin shared memory, sin barriers, sin tiling** — exactamente
  lo que el Mali hace bien. El matmul tiled (y la conv de la difusión) se
  ahoga en tráfico de shared memory + sincronías.
- **Síntesis H11+H25+H27:** la GPU no es débil *per se* — es débil en el
  **camino de compute con tiling/shared-mem** (conv/im2col) que usa la
  difusión. Por eso PBR (raster) ×40-114, ray march ×15-22, pero matmul
  y difusión ≈ CPU.
- `steps` apenas mueve la aguja en GPU (17-24 ms): la escena converge
  pronto y manda el coste de hit (shadow 32 + AO 5 + normal 4). En CPU
  64→256 solo +12% (368→413 ms) — mismas razones.
- Verificación **exacta** GPU vs CPU (mean 0.0000, max 0.002) → el shader
  y la réplica C++ son bit-comparables dentro de redondeo.

---

### Test 04 — conv 3×3: im2col+GEMM vs direct (fuera de ggml) — ✅ hecho

`conv_im2col/conv_matmul/conv_direct/conv_direct2/conv_direct3.comp` +
`convbench.cpp`. Workload VAE-like: 256², cin=32, cout=64, **2.42 GFLOP
por ruta**, timestamps por fase, 3 reps, réplica CPU verificada.

| Ruta | ms | GFLOP/s | vs A |
|---|---|---|---|
| **A: im2col (60.2) + GEMM tiled (293.2)** | **353.4** | **6.84** | **1× gana** |
| B1: direct naive (1 hilo = 1 píxel, bucle oc serial) | 2453.3 | 0.98 | ×6.94 lento |
| B2: direct v2 (1 hilo = 1 elemento de salida) | 1430.9 | 1.69 | ×4.05 lento |
| B3: direct v3 (v2 + 4 acumuladores ILP) | 551.0 | **4.38** | **×1.56 lento** |
| CPU 1 hilo (referencia) | 34815.6 | 0.07 | A = 98.5× CPU |

Verificación: A vs CPU **exacta (0.00e+00)**; B3 (orden de suma distinto)
mean 6.8e-8 ✓. Escalera de calidad del direct: **naive→ILP = ×4.5** (0.98
→ 4.38 GFLOP/s) pero nunca alcanza al GEMM.

**H28 — En Mali, im2col+GEMM le gana al direct limpio (×1.56 incluso el
mejor); el ×3.7 de H20 viene de sobrecostes de ggml, no de "direct es
mejor":**
- GEMM tiled (shared memory) reutiliza ambos operandos por tile; el direct
  re-lee entrada/pesos de L1/L2 por cada elemento y sigue siendo
  latency-bound incluso con ILP (4.38 vs 6.84 GFLOP/s).
- El techo del GEMM aquí (6.84) ≈ techo del matmul del Test 01 (H25) →
  el camino compute de ggml rinde igual; **la ventaja de conv-direct en
  ggml (H20: VAE 319 s vs 1220 s) debe venir de los sobrecostes del
  camino im2col de ggml** (materialización en host, copias extra, kernels
  pequeños, conversiones), que en nuestro banco limpio no existen.
- **Implicación para stable-diffusion.cpp:** atacar el *overhead* del
  camino im2col en ggml (no el GEMM) es donde está el ×3.7; un GEMM
  Vulkan más eficiente no desbanca al im2col por sí solo.
- Nota: `cin` debe ser múltiplo de 32 (k-tile del GEMM) o múltiplo de 4
  (v3); K=72 en el primer smoke rompía el GEMM (K/32 truncaba).

---

### Test 05 — GPU instancing sobre el metal — ✅ hecho

`inst.vert`/`inst.frag` + `instbench.cpp`: cubo indexado (36 idx) × N
instancias con transform en SSBO vía `gl_InstanceIndex`, **raster offscreen**
(sin present) 512², 3 estrategias:

- **inst** = 1 `vkCmdDrawIndexed(instanceCount=N)` (1 solo draw)
- **draws** = N draws de 1 instancia con `firstInstance=i` (grabación CPU)
- **indir** = N `vkCmdDrawIndexedIndirect` individuales desde buffer

| caso | N | record CPU | GPU | wall | µs/inst | píxeles |
|---|---|---|---|---|---|---|
| inst | 1k | 0.08 ms | 2.19 ms | 2.83 ms | 2.83 | 32 522 |
| inst | 10k | 0.08 ms | 4.69 ms | 5.30 ms | 0.53 | 176 588 |
| inst | 100k | 0.11 ms | 27.62 ms | 31.71 ms | 0.32 | 227 970 |
| **inst** | **1M** | **0.24 ms** | **158.98 ms** | 162.57 ms | **0.163** | 229 972 |
| draws | 1k | 1.49 ms | 1.66 ms | 2.97 ms | 2.97 | 32 522 |
| draws | 10k | 7.41 ms | 18.27 ms | 20.62 ms | 2.06 | 176 588 |
| draws | 100k | 68.12 ms | 169.29 ms | 181.99 ms | 1.82 | 227 970 |
| indir | 10k | 8.28 ms | 10.21 ms | 13.38 ms | 1.34 | 176 588 |
| indir | 100k | 73.32 ms | 159.54 ms | 180.62 ms | 1.81 | 227 970 |
| indir | 1M | 684.55 ms | 1040.73 ms | 1238.39 ms | 1.24 | 229 972 |

**H29 — El draw cuesta ~1.7 µs en GPU + ~0.68 µs de grabación CPU; el
instancing lo amortiza a 0.16 µs/objeto (×10):**

- **1 draw × N** es el ganador claro: 1M instancias en 159 ms de GPU,
  coste marginal **0.163 µs/instancia** y grabación CPU **0.24 ms** (constante).
- **N draws** paga ~1.7-1.8 µs/draw en GPU (10k→100k: 18→169 ms, lineal)
  **+ 0.68 µs/draw de grabación CPU** (68 ms por 100k) → 6-10× peor.
- **N draws indirectos** no mejora lo esencial: el driver sigue ejecutando
  N draws (indir 1M = 1041 ms GPU vs inst 1M = 159 ms = **×6.5 peor**);
  solo traslada coste a la GPU y encarece la grabación (684 ms).
- Coste fijo ~2.2 ms por frame (clear + render pass + readback 1 MB).
- Los píxeles saturan ~228k (instancias encima de ~0.92 NDC se salen) →
  el fill no es el cuello; **lo es el número de draws**.

**Gotchas driver:**
- `multiDrawIndirect = 0` en Mali-G57 (v1.r32p1) pese a
  `drawIndirectFirstInstance = 1` → `vkCmdDrawIndexedIndirect` con count>1
  no es válido; hay que emitir un indirecto por draw.
- **Los timestamps dentro del render pass no resuelven** (5-39 ticks para
  1M instancias); con `TOP_OF_PIPE`/`ALL_COMMANDS` dan valores creíbles.
- `die()` con `VkResult` por defecto (`VK_SUCCESS=0`) engaña: imprimir el
  código real devuelto por la llamada.

---

### Test 06 — Frame generation (interpolación A/B → frame medio) — ✅ hecho

`fg_scene.vert` (escena animada por push constant `t`, `amp` = desplazamiento
NDC entre A y B) + `fg_lerp.vert/frag` (fullscreen triangle, **input
attachments**, mezcla 50/50) + `framegen.cpp`.

Flujo por fase (1 submit + `waitIdle` cada una, con warmup propio):
render **A** (t=0) → **B** (t=1) → **Mid** (t=0.5, referencia real) →
**lerp** (frame generado) → readback de las 4 imágenes. Métricas: timestamps
GPU + wall por fase, y **PSNR** del frame generado vs el render real.

| N inst | amp (NDC) | render Mid | **lerp** | ahorro | PSNR lerp | PSNR repetir A |
|---|---|---|---|---|---|---|
| 5 000 | 0.005 | 3.26 ms | **1.87 ms** | 1.7× | 17.89 dB | 16.01 dB |
| 5 000 | 0.03 | 3.21 ms | **1.83 ms** | 1.8× | 12.33 dB | 10.99 dB |
| 100 000 | 0.005 | 53.72 ms | **1.55 ms** | **34.6×** | 19.25 dB | 17.27 dB |
| 100 000 | 0.03 | 36.99 ms | **1.17 ms** | **31.7×** | 13.37 dB | 11.48 dB |

(readback de 4 imágenes de 720×1280 = 4-6 ms, solo para medición.)

**H30 — Frame-gen: coste fijo ~1.5 ms (independiente de la escena), ahorro
proporcional a lo caro que sea renderizar; calidad limitada sin motion vectors:**

- **El lerp cuesta siempre ~1.2-1.9 ms** (fullscreen 720×1280, 1 pass de
  input attachments) — no escena con la escena. El render sí escala:
  3.2 ms @5k vs 37-54 ms @100k.
- **Ahorro:** ×1.7-1.8 cuando renderizar ya es barato (5k), **×31-35** cuando
  la escena es cara (100k). Regla: *frame-gen solo compensa si render >
  ~2× el coste del lerp*.
- **Calidad:** el lerp **siempre gana** a repetir el frame anterior
  (+1.9-2.1 dB en todas las configuraciones), pero el nivel absoluto
  (12-19 dB) es bajo porque **no hay motion vectors**: cada objeto en
  movimiento sale "fantasma/doble" en el frame generado (visible en
  `fg_gen.png` vs `fg_mid.png`). La calidad depende más del **desplazamiento
  por frame** (amp) que de la densidad: 0.005 NDC → 17.9-19.3 dB,
  0.03 NDC → 12.3-13.4 dB.
- **Conclusión para el proyecto:** un frame-gen tipo FSR3/DLSS3 necesita
  motion vectors (del G-buffer) para ser útil; el lerp puro solo sirve para
  escenas muy caras y movimiento lento. El coste de cómputo, sin embargo,
  **no es el problema** (1.5 ms).

**Gotchas del test (todos corregidos):**
- **Un único command buffer con 6 timestamps no delimita fases** en este
  driver: una fase colapsaba a 0.03 ms imposible y el coste aparecía en la
  siguiente. Solución: **1 submit + `waitIdle` por fase** (GPU ≈ wall en
  todas las fases tras el cambio).
- **Primer submit tras idle cuesta ~17 ms** (despertar del driver) → warmup
  propio por fase.
- **`savePPM` leía `W*3` bytes consecutivos de un buffer `W*4` (RGBA)** →
  franjas de color por desalineación de canales. Hay que expandir RGBA→RGB
  píxel a píxel. (El PSNR sí estaba bien: iteraba `i+=4`.)
- Escalas de objeto demasiado pequeñas (3-11 px) frente al desplazamiento
  por frame destruían el PSNR: subidas a 7-25 px.

---

### Test 09 — Coste de cambios de estado por draw — ✅ hecho

`state.vert`/`state.frag` + `statebench.cpp`: raster offscreen 720×1280,
N draws de 1 instancia con **push constant siempre** (si no, todos los
draws pintan el mismo cubo y el fill-rate falsea la comparación). Rotación
de K=8 handles idénticos por draw:

| caso (N=100 000) | record CPU | GPU | wall | µs/draw |
|---|---|---|---|---|
| **base** (1 pipe, 1 vbuf, 1 dset, dyn fijo) | 52.66 ms | **152.0 ms** | 169.7 ms | **1.697** |
| pipe ×8 | 71.52 ms (+36%) | 152.8 ms (**+0.5%**) | 168.2 ms | 1.682 |
| vbuf ×8 | 80.94 ms (+54%) | 177.0 ms (**+16%**) | 197.8 ms | 1.978 |
| dset ×8 | 61.19 ms (+16%) | 175.4 ms (**+15%**) | 197.1 ms | 1.971 |
| dyn por draw (viewport+scissor) | 73.57 ms (+40%) | 170.8 ms (**+12%**) | 189.6 ms | 1.896 |
| **TODO junto** | **84.34 ms (+60%)** | **186.6 ms (+23%)** | 207.6 ms | 2.076 |

(N=20 000 reproduce la misma forma: base 10.49/28.7 ms → TODO 35.45/36.8 ms.)

**H31 — Los cambios de estado cuestan poco en GPU (≤+23% con todo
rotándose) y nada en pipeline binds; el número de draws manda:**

- **Rotar pipelines = gratis en GPU** (+0.5%, dentro del ruido): el driver
  deduplica/hasha el estado idéntico. Solo cuesta **grabación CPU** (+0.19
  µs/draw, +36%).
- **Rotar vertex buffers o descriptor sets ≈ +15% GPU** (~+0.25 µs/draw):
  invalida cachés de entrada/descriptores.
- **Estado dinámico por draw (viewport+scissor) = +12% GPU** (~+0.20 µs/draw).
- **Con todo rotando a la vez: +23% GPU, +60% CPU** — y aun así el coste
  base **ya era 1.70 µs/draw**, idéntico al medido en H29.
- **Síntesis H29+H31:** el coste por draw (~1.7 µs) es estructural y los
  cambios de estado solo lo mueven ≤23%. **Para acelerar gráficos en este
  Mali conviene reducir el *número* de draws (instanciar, como en H29:
  ×10), no "ordenar" los cambios de estado** — el ahorro de ordenación es
  como mucho ~0.38 µs/draw frente a ~15 µs/draw que ahorra instanciar
  10 objetos en un draw.

---

## Resumen ejecutivo de la suite (Tests 00-09)

**Veredicto sobre H11 ("el cuello es el camino de compute de la difusión,
no la GPU en sí"): CONFIRMADO, con matices.**

| Test | Workload | GPU vs CPU | Hallazgo |
|---|---|---|---|
| 00 | vulkaninfo | — | Tesoro sin usar: subgroups 32, FP16/INT8, buffer_device_address, descriptor indexing, timeline semaphores, transform feedback, `timestampPeriod=76.92 ns` |
| 01 | matmul tiled | **×1 (empata)** | 5.7-7.3 GFLOP/s ≈ 1 hilo CPU, 0.5-1× con 8; overhead ~12 ms/dispatch → **H25** |
| 01b | pico ALU + FP16 real | pico **114 GFLOP/s**; FP16 = **×1.00** | FP16/INT8 descartados como palancas; kernels reales = **6% del pico** → el techo es de kernel → **H32** |
| 02 | PBR raster vs fake | **×39-114 a favor GPU** | hardware de raster dedicado; PBR real solo ×1.3-2.4 más caro que fake → **H26** |
| 03 | ray marching SDF | **×15-22 a favor GPU** | ALU SIMT puro sin shared-mem ni barriers → **H27** |
| 04 | conv 3×3 im2col vs direct | GPU = 98.5× CPU; **im2col+GEMM gana ×1.56 al mejor direct** | el ×3.7 de `conv-direct` en ggml es **overhead del pipeline im2col**, no aritmética → **H28** |
| 05 | GPU instancing | 1 draw ×N = **0.16 µs/obj** vs N draws = 1.7 µs | ×10 barato; indirectos NO ayudan (`multiDrawIndirect=0`) → **H29** |
| 06 | frame generation | lerp **1.2-1.9 ms fijo** vs render 3-54 ms | ×1.7 a ×34 de ahorro; calidad limitada **sin motion vectors** → **H30** |
| 09 | state changes | ≤**+23% GPU** con todo rotando | pipeline binds gratis en GPU; manda el nº de draws → **H31** |

### La frase que resume la suite

> **La GPU Mali no es débil: es débil exactamente en el tipo de compute que
> le pone la difusión (tiling + shared memory + barriers).**

| Workload | GPU vs CPU | Por qué |
|---|---|---|
| Raster PBR (H26) | **×39-114** | hardware de raster dedicado |
| Ray marching ALU (H27) | **×15-22** | SIMT puro, sin shared-mem ni barriers |
| Matmul tiled (H25) | **×1 (empata)** | shared memory + barriers = su punto débil |
| Difusión conv (H11) | **GPU pierde ×2.6** | im2col + tráfico + kernels pequeños ≈ peor aún que matmul |

### Gotchas transversales de medición en este dispositivo

1. **Timestamps dentro de un render pass no resuelven** (ticks basura);
   usar `TOP_OF_PIPE`/`ALL_COMMANDS` *fuera* del pass.
2. **Varios timestamps en un mismo command buffer no delimitan fases**
   (una fase colapsaba a 0.03 ms y su coste aparecía en la siguiente) →
   **1 submit + `waitIdle` por fase**.
3. **Primer submit tras idle = ~17 ms** de despertar del driver → warmup
   por fase siempre.
4. `VkResult` por defecto en helpers de error = `VK_SUCCESS` → engaña;
   imprimir el código real.
5. `VkPipelineShaderStageCreateInfo` incluye `flags` (desalinea los
   aggregate-init si se omite).
6. `out` es palabra reservada en GLSL; `VK_PIPELINE_BINDPOINT` no existe
   (es `VK_PIPELINE_BIND_POINT`).
7. Al copiar imágenes RGBA a PPM: expandir píxel a píxel (leer `W*3`
   bytes seguidos de un buffer `W*4` desalinea canales).
8. Un shader con `float16_t` **sin habilitar `shaderFloat16` en la creación
   del device** corre en camino indefinido → mide basura (por eso el test
   FP16 original "daba igual"); habilitar `VK_KHR_shader_float16_int8` +
   `storageBuffer16BitAccess` y verificar el SPIR-V con `spirv-dis`.
9. `glslc` no admite el sufijo literal `h` (`2.0h`) → usar el constructor
   `float16_t(2.0f)`.
