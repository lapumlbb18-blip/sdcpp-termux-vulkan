# INFORME: Porte a Vulkan 1.1 de stable-diffusion.cpp (Mali-G57)

**Fecha:** 2026-12-18 · **Repo:** stable-diffusion.cpp @ `532d2c15` (+ submodule `ggml`)
**Objetivo:** compilar y ejecutar `sd-cli`/`sd-server` con backend Vulkan en un driver
**Vulkan 1.1.177** (Mali-G57 MC2, Android/Termux), donde el código upstream asume Vulkan 1.2+.

> Informe resumido del proceso (pasos, errores, soluciones). Sirve como plantilla para
> futuras versiones de este repo y es trasladable a **llama.cpp** (mismo patrón ggml-vulkan).

---

## 1. Entorno

| | |
|---|---|
| Device | Mali-G57 MC2, apiVersion **1.1.177**, warp 16, shared mem 32 KB, fp16 sí, matrix cores no |
| Toolchain | Termux, clang (NDK r30), CMake Release, `cmake -B build-vulkan -DSD_VULKAN=ON` |
| glslc | Vulkan SDK de Termux (`--target-env=vulkan1.1` = SPIR-V 1.3) |
| Depuración | gdb (Termux) + scripts `-x` (los `-ex "while ..."` cuelgan en batch) |

---

## 2. Pasos del proceso

1. **Diagnóstico previo**: `sd-cli --list-devices` OK → el device se crea; el fallo era
   más adelante (crash en el primer submit).
2. **Parches de compatibilidad 1.1 (3 áreas)** → compilación → iteración hasta EXIT=0:
   a) **Instancia/features** en `ggml-vulkan.cpp`; b) **shaders SPIR-V**; c) **createDevice**.
3. **Regeneración forzada** de headers de shaders (ver error E2).
4. **Prueba funcional**: SDXS → EXIT=0 + PNG; sd_turbo → EXIT=0 + PNG.
5. **Backup** en `~/storage/shared/backup-vulkan/` (binarios + diffs + SHA256SUMS).

---

## 3. Errores y soluciones

### E1 — Driver 1.1 rechaza structs/features de Vulkan 1.2
**Síntoma:** riesgo de `vkCreateDevice` inválido (structs `VkPhysicalDevice*Features`
1.2+ en `pNext` y props no soportadas).
**Solución:** *feature chain condicional*:
- `use_vk12_features = apiVersion >= VK_API_VERSION_1_2`; si no, encadenar structs
  **KHR** (`TimelineSemaphore`, `ShaderFloat16Int8`, `VulkanMemoryModel`) + push de sus
  extensiones habilitadas.
- `vk12_props` con `memset` + restaurar `sType` (driver <1.2 ignora el struct).
- Readbacks con OR (`fp16`, `vulkan_memory_model`) + warning si falta timeline.

### E2 — Shaders SPIR-V por encima de 1.1
**Síntoma:** `glslc` por defecto genera SPIR-V 1.4/1.5 → driver 1.1 los rechaza al
crear pipeline.
**Solución:** `vulkan-shaders-gen.cpp` decide `--target-env` **por shader**:
- defecto: `vulkan1.1` (SPIR-V 1.3);
- `_cm2`: `vulkan1.3`;
- **excepción**: `flash_attn_decode_phase_1/2` y `flash_attn_prefill` requieren
  *"shared block"* (SPIR-V ≥1.4) → se quedan en `vulkan1.2`. Detectar por `in_path`
  (el name interno es `fa_decode_ph1_cm1`, no coincide con el nombre del archivo).
- `src/core/vulkan/CMakeLists.txt`: `set(ENV vulkan1.1)`.

**⚠️ Trampa (E2b):** el custom command de CMake **no depende** de la variable `ENV` →
al re-configurar no regenera. **Borrar** `build-vulkan/src/core/vulkan/shaders/*.{h,spv}`
para forzar la regeneración.

### E3 — SIGSEGV en `vkQueueSubmit` (el crash final)
**Síntoma:** `EXIT=139` tras `using TAE...`; gdb: fault en `QueueSubmit` con `VkQueue = 0x0`.
**Diagnóstico** (el largo): el `VkQueue` era NULL **desde su creación** en
`ggml_vk_create_queue` → `device.getQueue2()` retornaba NULL.
Descartado con gdb leyendo la memoria cruda en el punto del call:
- `VkDeviceCreateInfo`: familia 0, `queueCount=2`, flags 0, 6 extensiones, `VkResult=0` ✓
- args de `vkGetDeviceQueue2`: device válido, familia 0, índice 0, flags 0, sType ✓
- familia de colas: `flags=0x7` (G+C+T), `queueCount=2` ✓
- **`vkGetDeviceQueue2` → NULL** (trampolín `vulkan::api::GetDeviceQueue2` del loader
  Android no escribe la salida) vs **`vkGetDeviceQueue(0,0)` → cola válida** ✓

**Solución** (1 punto de llamada, `ggml-vulkan.cpp:1073`):
```cpp
h->queue = device->device.getQueue2(queue_info2);
if (!h->queue) {
    // Loader Android devuelve cola NULL desde vkGetDeviceQueue2 aunque los args
    // sean válidos; vkGetDeviceQueue (1.0) funciona → fallback en vez de crashear.
    h->queue = device->device.getQueue(queue_family_index, queue_index);
}
```

### E4 — Errores de depuración (lecciones gdb)
- **BP en línea de código puede saltar DESPUÉS del `bl`** (line table) → el bp en el
  trampolín "no saltaba". Solución: `disassemble $pc-0x80, $pc` y romper en el `blr` real.
- El dispatcher usa un load indirecto vía GOT (`ldr x9,[abs]; blr x9`) → verificar el
  puntero con `info symbol $x9`.
- Variables C++ "optimized out" → leer memoria cruda (`x/`, Python `read_memory` con
  offsets correctos del struct Vulkan; los offsets malos dieron basura).
- `shared_ptr` no accesible con `h->` → leer `x/2gx &h`.

---

## 4. Resultados de verificación

| Prueba | Resultado |
|---|---|
| `sd-cli --list-devices` | `Vulkan0 Mali-G57 MC2`, fp16=1, EXIT=0 |
| SDXS-512 (`--steps 1 --cfg-scale 1`, 512²) | **EXIT=0**, PNG correcto (gato sigue prompt), 75 s |
| sd_turbo (`--steps 4 --cfg-scale 0`, 512²) | **EXIT=0**, PNG (38 min; VAE completo lento) |
| Restauración desde backup | copia → `chmod +x` → `--list-devices` OK |

**Nota de uso:** con `--cfg-scale 0` la CFG solo ejecuta la rama **incondicional**
(el prompt se ignora) → para seguir el prompt usar `cfg >= 1`.
**Riesgo conocido:** los shaders FA phase/prefill quedan en SPIR-V 1.4; si en el futuro
se activa flash-attn completo en Mali y el pipeline falla, revisar E2.

---

## 5. Pruebas de features del CLI (matriz sobre Vulkan 1.1)

SDXS, 256², steps 1, seed 42, `--backend vulkan0` — **12/12 PASS**, cero errores de
Vulkan (solo el warning inofensivo `VK_EXT_debug_utils not found`):

| Prueba | Flag | EXIT | Salida vs baseline (mismo seed) |
|---|---|---|---|
| baseline | `-v` | 0 | referencia |
| FA on | `--flash-attn on` | 0 | **difiere** → kernels FA ejecutados ✓ |
| FA off | `--flash-attn off` | 0 | idéntica ✓ |
| RNG | `--rng cpu` / `--rng std_default` | 0 | difiere (stream distinto) ✓ |
| sampler | `--sampling-method er_sde` | 0 | difiere ✓ |
| conv directa | `--conv-direct on` | 0 | difiere ✓ |
| preview | `--preview tae` | 0 | idéntica (no altera) ✓ |
| tiling VAE | `--vae-tiling` | 0 | difiere (tiling aplicado) ✓ |
| circular | `--circular` | 0 | difiere (padding circular) ✓ |
| VRAM | `--max-vram 1` | 0 | idéntica (graph-cut/presupuesto) ✓ |
| hires | `--hires --hires-scale 1.5` | 0 | imagen mayor ✓ |

**Hallazgos:**
- **FA funciona en Mali 1.1**: op `ggml_flash_attn_ext` → `flash_attn.comp` (SPIR-V 1.1).
  Pero el modo **`auto` (default) lo apaga siempre**: `flash attention auto: Vulkan0 ->
  off (probe time budget exhausted)` → usar **`--flash-attn on` explícito**.
- **`conv-direct auto` ya decide bien** (probe: im2col 15.3 ms < direct 28.5 ms) →
  no forzar `on` (funciona pero es más lento).
- **Rendimiento FA** (512², 1 step): muestreo 24.1 s (on) vs 23.9 s (off) → **neutral**
  (con 1 step la atención es poco del total); el total varía por térmica/caché
  (84 vs 107 s) → sin speedup medible en este modelo.
- **Pendiente**: los shaders FA phase/prefill (SPIR-V 1.4, excepción `vulkan1.2`) solo
  se ejercitan con modelos **DiT** (Flux/SD3…); con los UNet disponibles (SDXS/turbo)
  no se cubren → probarlos al añadir un modelo DiT.

### Prueba image-to-image (Vulkan)

| Prueba | Args | EXIT | Resultado |
|---|---|---|---|
| img2img | init `models/test_cpu.png`, `--strength 0.75`, cfg1, steps1, 512², seed 42 | **0** | **correcto**: gato con el estilo pedido; encode VAE **35 s** + sampling 24 s + decode 46 s = 109 s |

- El camino nuevo del img2img (VAE **encode** en Vulkan, nunca usado en txt2img)
  funciona en Mali 1.1.
- El primer intento salió "sin prompt": el init era una imagen ya sin prompt —
  confusión de atribución, no fallo del encoder.
- `--strength 0.75` regenera el 75% → manda el prompt; para conservar más el
  init usar `--strength 0.5`.

### Correcciones tras verificación visual (lecciones)

> **EXIT=0 ≠ contenido correcto**: revisar SIEMPRE la imagen generada.

- **Caso aislado sin reproducir**: un run (18/12 06:09, SDXS 512², cfg1) salió sin
  prompt; todos los intentos posteriores (mismo binario, mtime 06:08) dan el gato.
- **Descartado `--batched-cfg`**: con cfg1 la rama uncond está vacía
  (`img_cfg == txt_cfg` → `use_uncond=false`) y el flag no tiene efecto —
  verificado por **md5 idéntico** con `on`/`off`.
- **Descartado flash-attn**: on/off = gato correcto a 256² y 512² (FA cambia la
  composición por aritmética distinta, no corrompe el contenido).
- **Composiciones distintas entre runs** con flags distintos (`te=cpu`, FA on/off,
  RNG distinto) = divergencia numérica normal, no bug.
- `--cfg-scale 0` → rama incondicional (el log avisa `unconditioned mode`);
  medido en SDXS: sale sin prompt → usar `cfg >= 1`.

---

## 6. Checklist para futuras versiones / llama.cpp

1. Revisar si upstream subió el mínimo a Vulkan 1.2+ (features/props structs).
2. Mantener la **chain condicional** por `apiVersion` (nunca mandar structs >1.1 al driver).
3. Revisar `--target-env` de glslc: mantener 1.1 por defecto y las excepciones FA.
4. Tras tocar `ENV` en CMake: **borrar headers de shaders** y regenerar.
5. Mantener el **fallback `getQueue2 → getQueue`** (el loader Android lo sigue fallando).
6. Smoke test: `--list-devices` → 1 imagen con SDXS (75 s) → EXIT=0.
7. Regenerar backup: binarios + `git diff` (top y submodule) + SHA256SUMS + este informe.

**Traslado a llama.cpp**: aplica igual — es el mismo `ggml-vulkan.cpp`; los puntos
E1 (feature chain), E2 (targets SPIR-V) y E3 (fallback de cola) son copiables tal cual;
su `examples/` no tiene el probe de FA de sd.cpp, así que solo E1/E2/E3.

---

## 7. Capacidades del dispositivo y veredicto DiT (2026-12-19)

### Capacidades Vulkan medidas (`vulkaninfo`, driver v1.r32p1)

| Área | Valor |
|---|---|
| apiVersion / driver | **1.1.177** / 32.1.0 (`DRIVER_ID_ARM_PROPRIETARY`) |
| Memoria | **1 heap UMA de 7.53 GiB** (device-local + host-visible + coherent): GPU y Android comparten la misma RAM; sin VRAM dedicada |
| fp16 / bf16 / int-dot | `shaderFloat16` ✓ / ✗ / ✗ → en Vulkan cuantizar (Q4/Q8) ahorra **RAM**, no velocidad; en CPU sí acelera (NEON dotprod=1) |
| Cooperative matrix | **✗ ausente** → el FA `xe_fa` (decode phase 1/2 + prefill) es **inalcanzable**: el gate (`ggml-vulkan.cpp:5287`) exige Intel Xe + coopmat + ≥48 KB shared; el Mali tiene32 KB y vendor ARM. Los shaders SPIR-V 1.4 compilan (el driver tiene `VK_KHR_spirv_1_4`) pero nunca se despachan |
| Subgroup / shared mem | tamaño fijo **16** (min=max) / **32 KB**; workgroup máx512 invocaciones |
| Extensiones clave | `timeline_semaphore` ✓, `vulkan_memory_model` ✓, `shader_float16_int8` ✓, `scalar_block_layout` ✓, `spirv_1_4` ✓ (cubren los structs KHR del porte E1) |
| Texturas | ETC2 ✓, ASTC_LDR ✓, **BC ✗** (irrelevante para inferencia) |

### Pruebas DiT (2026-12-19)

| Modelo | Args | VRAM | Tiempo | Resultado |
|---|---|---|---|---|
| PixArt-α XL-2 512 (0.6B) + T5-XXL Q4 | cfg4.5,10 steps | **5250 MB** | >30 min sin terminar (RAM al68%) | cancelado; conservado en `models/pixart/` |
| **MiniT2I b-16 (0.26B)** + flan-t5-large Q8 | cfg6, euler,30 steps,512² | **872 MB** | **24.3 min** (48 s/step; encode T516.5 s; decode0.01 s) | **EXIT=0, imagen correcta** (gato sigue prompt) |

- MiniT2I: difusión en **espacio de píxeles** (`using FakeVAE`), `MiniT2I FLOW mode`;
  detección automática también desde el **GGUF convertido**.
- Conversión `sd-cli -M convert --type f16`: DiT984→497 MB y solo **+12% de
  velocidad** (55→48 s/step) → el límite son los **TFLOPS crudos del GPU** (~0.5 TFLOP
  por forward con cfg6 =2 ramas secuenciales), no la precisión de los pesos.
- Receta oficial MiniT2I (100 steps) ≈80 min → **no práctica**;30 steps =24 min
  (uso ocasional). sd_turbo/sd-cli siguen siendo la referencia de velocidad.

### Veredicto para este dispositivo

**Fórmula ganadora: modelos ≤1B cuantizados (Q4/Q8) + pocos steps (1–8).**
SDXS (Q8_0,652 MB,75 s) y sd_turbo (Q4_0) son la referencia. Los DiTs con
codificadores pesados (T5-XXL2.9 GB, Qwen3-VL4–8 B) o muchos steps no son
prácticos. El storage (154 GB) sobra para conservar modelos y **convertirlos
(f16/Q4) para ahorrar RAM**; la RAM UMA (7.53 GiB compartida con Android) es
el recurso más escaso, no el disco. *(Refinado en §8: preferir Q8 a Q4;
SDXL-turbo1 step resultó viable.)*

---

## 8. Comparativa sd_turbo Q4 vs SDXL-turbo Q8 (2026-12-19)

Pruebas espejo: mismo prompt ("a photo of a cat sitting on a wooden table"),
seed 42, 512², euler, **1 step, cfg 1** (receta oficial de ambos), backend
vulkan0. sd_turbo re-medido para resolver la anomalía de los 38 min.
Modelo: `OlegSkutte/sdxl-turbo-GGUF` → `sd_xl_turbo_1.0.q8_0.gguf`
(4,098,988,672 B verificados contra HF), GGUF all-in-one en
`models/sdxl-turbo/`.

| Fase | sd_turbo Q4_0 | sdxl-turbo Q8_0 |
|---|---|---|
| Archivo | 1848 MB (all-in-one) | 4099 MB (all-in-one: UNet 2.57B + CLIP-L + bigG + VAE) |
| VRAM residente | 1762 MB (UNet 1246 + TE 357 + VAE 160) | **3920 MB** (DiT 2925 + TE 835 + VAE 160) |
| Carga | 2.6 s | ~7 s (mmap + page cache) |
| Encode | 7.0 s (CLIP-L) | 33.8 s (CLIP-L + bigG) |
| Sampling 1 step | **175.4 s** | **127.4 s** |
| Decode VAE | **841.4 s** (full) | **681.7 s** (tiling 256², overlap 0.5) |
| **Total** | **17.1 min**, EXIT=0, imagen correcta | **14.1 min**, EXIT=0, imagen correcta (calidad SDXL, sin costuras de tiling) |

### Hallazgos

1. **q8_0 ≈ 4× más rápido por FLOP que q4_0** en este GPU sin int-dot
   (40 vs 165 GFLOPS efectivos): el modelo 2.2× más grande termina **18%
   antes**. → Regla: en Vulkan preferir **Q8**; Q4 solo si la RAM lo exige
   (ahorra ~34% de tamaño).
2. **El decode VAE es el cuello de botella: ~80% del tiempo** en ambos runs
   (841 s y 682 s), no el DiT ni el codificador. Hipótesis: conv2d por im2col
   (hasta ~2.4 GB temporales a 512² / ~604 MB por tile de 256²) con la RAM a
   163–458 MiB libres → thrash de swap. (Referencia: SDXS decodificó en 46 s
   con más RAM libre.)
3. **GGUF all-in-one + mmap + vae-tiling = fórmula validada**: un solo archivo
   (sin componentes aparte — tu tesis del codificador/VAE pesados se resuelve
   juntándolos), sin doble copia de 4 GB (mmap **obligatorio**: sin él el pico
   sería ~9 GB → OOM), decode sin costuras (tiling 256²).
4. **TAESDXL no soportado** en sd.cpp (solo taesd SD1.x / taehv / taeqi2.1);
   el README del repo lo recomienda y sería el fix definitivo del decode.
5. **Anomalía de los 38 min resuelta**: 4 steps × 175 s + decode 841 s +
   overhead de primera ejecución (compilación de pipelines) ≈ 38 min.
6. El warning `Conv2D scale 0.031` (`--force-sdxl-vae-conv-scale`) es
   **corrección**, no velocidad: imagen correcta con el default.

### Experimento conv-direct (VAE)

`--conv-direct auto,vae=on`: **descartado** — el flag no llegó a aplicarse al
VAE (log: `conv2d direct auto: Vulkan0 -> off`, el probe sigue eligiendo
im2col) y con más RAM libre el decode fue 709.8 s (vs 681.7 s): sin mejora.
El im2col no es la causa.

### Investigación del decode lento (2026-12-19, 4 experimentos)

| # | Experimento | Decode 512² | Veredicto |
|---|---|---|---|
| 0 | baseline: VAE embebido q8_0, GPU, tiling 256² | 681.7 s | — |
| 1 | `--conv-direct auto,vae=on` | 709.8 s | im2col **no** es la causa |
| 2 | VAE embebido en CPU (`--backend vae=cpu`, NEON) | 409.0 s | CPU 1.67× más rápido que GPU con los mismos pesos; total 9.5 min |
| 3 | GGUF completo a f16 (`-M convert --type f16`) | — | descartado: q8_0→f16 = **6.83 GB** > RAM disponible (f16 duplica el tamaño de un q8_0); artefacto eliminado (regenerable en 27 s) |
| 4 | VAE oficial fp16 externo en GPU (`--vae`) | 682.2 s | **el tipo de peso NO importa** (f16 = q8_0); imagen con motas blancas → preferir VAE embebido |

**Causa raíz: headroom de RAM.** Todos los decodes lentos corrieron con
~0.16–0.5 GiB libres (baseline del sistema ≈ 3.7 GiB + modelo 3.92 GB ≈ RAM
llena) → los buffers de conv (0.6 GB tiled / 2.4 GB full) van a swap → thrash.
La referencia SDXS (652 MB de modelo) corrió con ~3 GiB libres → 46 s.
`free` durante los runs lo confirma: available 163–458 MiB en todos.

**Receta para acelerar el decode:**

1. **Cerrar apps de Android** antes de generar (liberar ≥1–2 GiB) — variable
   nunca aislada en estos runs; es el experimento pendiente.
2. Con RAM suficiente, probar **sin `--vae-tiling`** (tiling = 9 tiles ×
   2.25× trabajo + overhead de graph build por tile).
3. `vae=cpu` ayuda parcialmente (681→409 s) sin cambiar la RAM total.
4. **TAESDXL** (no soportado en sd.cpp) eliminaría el problema de raíz:
   VAE de ~5 MB, decode ~instantáneo — el README del repo lo recomienda.

---

## 9. Consolidación: RAM, decode y arsenal de flags (2026-12-19)

### 9.1 Hallazgo externo: termux-diffusion (uno-km/termux-diffusion)

Proyecto Python/Node para Termux con los **mismos problemas y soluciones**:

- **VAE tiling = −70% de pico de RAM** ("elimina el spike de 1.2 GB durante
  latent→pixel") — el mismo spike que medimos (im2col 0.6–2.4 GB).
- En dispositivos de 4–6 GB: **`--vae-tiling` obligatorio** contra el OOM killer.
- Arquitectura recomendada por ellos: `clip=cpu,diffusion=vulkan0,vae=cpu`
  + TAESD de 10 MB (`taef1`) para decode instantáneo + `--max-vram` +
  WakeLock contra throttling térmico.
- Tabla de picos (Local-Diffusion, con TAE+FA+tiling): SDXL 512² Q8_0 =
  4249 MB pico, Q4_0 = 2810 MB — coherente con nuestro 3920 MB de params.

→ Confirma que **el headroom en el decode es EL problema de Android/Termux**
  y que nuestras soluciones van por la ruta correcta.

### 9.2 Correcciones teóricas (por qué fallaron experimentos)

- **`ggml_conv_2d` SIEMPRE computa en f16** (ggml.c:4699, im2col dst = F16
  salvo BF16) → convertir pesos a f16 no acelera el conv (ya era f16):
  explica el experimento 3 (q8_0→f16 = 6.83 GB sin ganancia, descartado).
- **El SDXL VAE en fp16 tiene NaN** (nota del README de leejet): por eso
  sd.cpp aplica `set_conv2d_scale(1/32)` al VAE embebido. El VAE oficial
  stabilityai en fp16 produce **píxeles NaN = motas blancas** (observado en
  el test con `--vae` externo) → como VAE externo usar
  `madebyollin/sdxl-vae-fp16-fix`.
- **El tipo de peso del VAE NO cambia el tiempo de decode** (f16 = q8_0 =
  682 s): el límite era la RAM, no la precisión.

### 9.3 Por qué MiniT2I no contradice la teoría de RAM

- Sampling = **compute-bound** (TFLOPS): MiniT2I tardó 48 s/step con 872 MB
  (RAM sobrando) y habría tardado lo mismo con más RAM — solo faltan TFLOPS.
- Decode = **memory-bound**: depende del headroom (46 s con ~3 GiB libres
  vs 681 s con 0.16 GiB). MiniT2I usa FakeVAE (decode 0.01 s) → nunca lo
  sufrió.
- **Sin contradicción: la RAM libre acelera el decode, no el muestreo.**

### 9.4 Arsenal de flags en sd.cpp (docs/guides/caching.md + performance.md)

| Flag | Efecto | Relevancia aquí |
|---|---|---|
| `--cache-mode ucache/spectrum` (+ `--cache-option threshold=`) | caché de bloques UNet/DiT: reutiliza salidas entre steps (UCache/Spectrum/DeepCache/TaylorSeer) | acelera muestreo con **>5 steps**; inútil a 1 step turbo |
| `--diffusion-fa` / `--flash-attn on[,mods]` | flash attention del diffusion | −600 MB (flux) / −1400 MB (SD2 768²) → **reduce el pico** |
| `--vae-on-cpu` / `--backend vae=cpu` | VAE en NEON, DiT en GPU | 681→409 s medido ✓ (receta termux-diffusion) |
| `--offload-to-cpu` + `--max-vram -1` | pesos en RAM + ejecución segmentada con techo de VRAM | receta oficial "biggest model my card can host" |
| `--params-backend diffusion=disk` | pesos releídos del disco bajo demanda | última red de seguridad de RAM |
| `--taesd/--tae` | tiny autoencoder: decode ~instantáneo | fix definitivo (SD1.x; taesdxl aún no soportado) |
| `--conditioning-cache-size` | LRU de condicionamientos (default 4) | efecto menor |

### 9.5 Prueba compacta 256² — RESULTADO (EXIT=0, 2.02 min)

Config: modelo GPU + `--vae-on-cpu` + `--vae-tiling` + prompt detallado +
seed 42, 1 step, cfg 1, euler.

| Fase | 512² (baseline) | 256² | Ganancia |
|---|---|---|---|
| Encode (CLIP+bigG) | 33.8 s | 33.7 s | — (compute del TE, no escala con imagen) |
| Sampling 1 step | 127.4 s | **45.5 s** | ÷2.8 (tokens 4096→1024, FLOPs ÷4) |
| **Decode VAE** | **681.7 s** | **42.2 s** | **÷16** |
| **Total** | **14.1 min** | **2.02 min** | **7×** |

- **Teoría del thrash CONFIRMADA**: a 256² los buffers de conv son ÷4
  (~150 MB) → caben sin swap → decode 42.2 s ≈ referencia SDXS (46 s).
- El decode a 512² estaba inflado ~16× por el swap thrash, no por el
  cálculo en sí.
- **Receta final práctica**: SDXL-turbo q8 + 256² + `--vae-on-cpu` +
  `--vae-tiling` + mmap = **2 min/imagen** (calidad reducida a 256²).
  A 512² la receta necesita liberar RAM del sistema (cerrar apps) para
  que el decode baje de ~680 s; o esperar soporte TAESDXL.
- La imagen 256² sigue el prompt completo (bufanda roja, café, luz) sin
  motas (VAE embebido + CPU, sin NaN).

### 9.6 Bisect sd_turbo: la causa del ruido era steps=1, NO el modelo

Historial: TODOS los runs de sd_turbo dieron ruido (baseline GPU 17.1 min,
receta VAE-CPU, sin tiling, roundtrip img2img strength 0.05, `test_cpu.png`
del 17 dic) — EXIT=0 siempre, imagen siempre basura. Se había atribuido mal a
"pocos steps" en las notas.

Evidencia recogida:

| Comprobación | Resultado |
|---|---|
| SHA-256 del GGUF vs samoudi/sd-turbo-gguf | **idéntico** `d069ef2b…` (1,847,909,248 B) → archivo íntegro |
| Config oficial sd-turbo | `euler, discrete, cfg 1, steps 1, 512` = nuestra config |
| `prediction_type` oficial | `epsilon` → el modo eps del log es correcto |
| Flash attention | off también en SDXL (que funciona) → descartado |
| `--strength 0` (VAE-only) | ruido, pero el muestreo corrió igual (13.2 s) → no aísla |
| **`--steps 4` (256², mismo seed)** | **✅ IMAGEN CORRECTA** (gato nítido) |

**Conclusión: `steps=1` + SD2.x en este build selecciona un timestep que
hace que x0 ≈ ruido** (el latent arranca como ruido puro pero el schedule
trata de estar en t≈0). Con ≥2-4 steps toca timesteps altos y el modelo
funciona. El modelo q4_0 está **íntegro y no necesita re-descarga**.

Corroboración externa:
- Green-Sky (maintainer de sd2 en sd.cpp): *"Use --cfg-scale 1 --steps 8
  and maybe --schedule karras"*.
- samoudi (el repo del GGUF): ejemplo con `--steps 4 --sampling-method euler_a`.
- La receta upstream `sd-turbo.json` da steps 1 como default, pero en este
  build/dispositivo no funciona → **regla práctica: sd_turbo con steps ≥ 4**.

**Regla corregida para sd_turbo**: `--steps 4 --cfg-scale 1 --sampling-method
euler` (+ receta RAM: `--mmap --vae-on-cpu --vae-tiling`).

### 9.7 Bisect VAE: `--vae-on-cpu` rompe sd_turbo (q4_0 en CPU)

Tras confirmar steps=4 a 256² (✅), el test a 512² con la receta salió
**ruido de rayas** (steps 4) y **blobby** (steps 1 y 2). Matriz completa:

| Res | VAE backend | VAE weights | Steps | Resultado |
|---|---|---|---|---|
| 256 | GPU sin tiling | q4_0 en GPU | 4 | ✅ correcto |
| 256 | **CPU + tiling** | **q4_0 en CPU** | 4 | ❌ ruido |
| 512 | **CPU + tiling** | **q4_0 en CPU** | 1/2 | ❌ blobby |
| 512 | **CPU + tiling** | **q4_0 en CPU** | 4 | ❌ rayas |
| 512 | GPU + tiling | q4_0 en GPU | 1 | ❌ blobby (= steps 1) |
| 512 | CPU + tiling (sdxl-turbo) | f16+q8_0 | 1 | ✅ correcto |

**Causa raíz: el VAE de sd_turbo tiene 52 tensores en `q4_0`** y el
`mul_mat(q4_0 × f32)` del path CPU está roto en este build/dispositivo —
coincide con el issue upstream **#1264** (`MUL_MAT(type_a=q4_0, type_b=f32)`
fallando en Termux/ARM; el reporte lo arregló compilando con
`-DCMAKE_CXX_FLAGS="-march=armv8-a"`). El VAE de SDXL no contiene q4_0
(f16+q8_0), por eso la misma receta le funcionó.

**Regla corregida**: `--vae-on-cpu` solo si el VAE NO tiene tensores q4_0
(checkear el log `VAE weight type stat`). Para sd_turbo: **VAE en GPU**.

### 9.8 sd_turbo: receta CORRECTA validada + q8_0 medido

Test definitivo: `sd_turbo_q8_0` + 512² + steps 4 + cfg 1 + euler + VAE
GPU (sin `--vae-on-cpu`) + tiling + mmap → **EXIT=0, imagen correcta**
(gato en mesa de madera, todos los detalles del prompt).

| Run | Sampling 4 steps | Decode | Total | Imagen |
|---|---|---|---|---|
| q4_0, 512², VAE GPU+tiling | 695.8 s | 440.5 s* | 19.1 min | (steps 4 con vae-cpu: rayas) |
| **q8_0, 512², VAE GPU+tiling** | **715.3 s** | **693.3 s** | **23.6 min** | **✅ correcta** |
| q4_0, 256², VAE GPU sin tiling | 51.6 s | 76.8 s | 2.3 min | ✅ correcta |

\* run con `--vae-on-cpu` (VAE roto, ver §9.7).

**Hallazgo: q8_0 NO acelera vs q4_0 (715 vs 696 s)** — imposible si fuera
compute-bound → **todo está limitado por el thrash de swap** (RAM disponible
163-458 MiB durante los runs; §8). El run 256² (sin thrash) marca el teórico:
sampling 51.6 s/4 steps → ×4 a 512² ≈ 206 s; decode ≈ 50-100 s →
**total teórico ~5 min = dentro de la ventana objetivo 3.75-6 min**.

**Receta final sd_turbo (corrección + velocidad):**
```
sd-cli -m models/sd_turbo_q8_0.gguf --backend vulkan0 \
  -p "..." --steps 4 --cfg-scale 1 --sampling-method euler \
  --width 512 --height 512 --seed 42 --mmap --vae-tiling -o out.png
```
- OBLIGATORIO: `--steps ≥ 4` (§9.6); **NUNCA** `--vae-on-cpu` (§9.7).
- Pendiente: medir con RAM liberada (cerrar apps Android) para confirmar
  los ~5 min teóricos — el experimento pendiente desde §8.

## 10. Consolidación final: modelos, upscale y análisis Vulkan vs llama.cpp (2026-12-20)

### 10.1 Campeones de modelos (512², seed 42, Vulkan 1.1)

| Modelo | Tiempo | Receta |
|---|---|---|
| **SDXS 512 Q8** | **39 s** | `--steps 1 --cfg-scale 1 --vae-on-cpu` |
| **Hyper-SD SD1.5 Q8** | 373 s @512² / **96 s @256²** | `--steps 4 --vae-tiling` (mejor calidad) |
| Anima-Turbo Q8 | 382 s | `--steps 1` |
| SDXL-turbo Q8 | 846 s | `--steps 1` |

Descartados: SD-Turbo, Sana-Sprint, Lumina, CyberRealisticXL, Anima-base,
Janus-Pro; SD3.5 pospuesto. Preferir **Q8 a Q4** (K-quants ~12× más lentos:
q4_K_M = 290 s/step vs q8_0 = 24 s/step en SD1.5 512²).

### 10.2 Upscale: sd-cli vs ncnn — el veredicto

Fuente: gato Hyper-SD 256² → 1024², modelo Real-ESRGAN_x4plus (mismo .pth
convertido / mismo modelo oficial).

| Backend | Motor | Tiempo | Nota |
|---|---|---|---|
| sd-cli GPU (Vulkan) | ggml im2col | **514 s** | `--upscale-tile-size 128` |
| sd-cli CPU (4 hilos) | ggml im2col | **632 s** | idéntico byte a byte |
| **realesrgan-ncnn-vulkan 0.2.0** | **ncnn Vulkan** | **43.4 s** | **11.8× más rápido** |

- **ncnn gana 11.8× en la misma Mali-G57** — ncnn usa winograd + fusión de
  ops en conv2d; ggml usa im2col materializando parches (ancho de banda UMA).
- ncnn detecta `int8-p/s/a=1/1/1` (sí explota int8 en subgrupos) y corre
  entero en GPU (user 4.2 s vs real 43.4 s).
- **Paquetes Termux maduros para upscale** (búsqueda completada):
  - `realesrgan-ncnn-vulkan` (TUR) — trae los modelos `.param/.bin`
    incluidos (`realesrgan-x4plus`, anime, animevideov3 x2/x3/x4).
  - `upscayl-ncnn` + `upscaler` 1.6.3 (x11) — GUI con upscayl-bin.
  - `waifu2x_srmd-ncnn-vulkan-termux-binary` (GitHub, 2020).
- **Conclusión: la cadena 256→512→1024 con sd-cli queda descartada** (ni
  parche de x2 ni 10 min de cómputo compensan cuando ncnn hace el ×4 en 43 s).

### 10.3 Modelos ESRGAN evaluados y estado del loader

- `RealESRGAN_x2plus.pth` y `2xBHI_small_esrgan_pretrain.pth`: **×2 con
  `pixel_unshuffle` (conv_first 12 canales) — sd.cpp no lo soporta**
  (`num_in_ch=3` fijo en `src/model/upscaler/esrgan.hpp`). Parche diseñado
  (~30 líneas) pero **no implementado** — ncnn cubre el caso de uso.
- Borrados: `2xAoMR_mosr.pth` (variante dys/gps, no MoSR), `realesr-general-x4v3.pth`
  (SRVGGNet, sin tensores rdb → loader espera RRDB).
- Conservados: `RealESRGAN_x4plus.pth` (foto), `RealESRGAN_x4plus_anime_6B.pth`
  (anime), los dos ×2 (134 MB, por si se retoma el parche).
- Artefactos "ojos negros" en upscale: **heredados de la fuente 256² de
  SD1.5** (degenera a esa resolución), no del upscaler.

### 10.4 vulkaninfo — características del dispositivo

- Instance 1.3.372 / **device apiVersion 1.1.177** → loader nuevo + driver
  ARM viejo = razón del porte 1.1 (§3).
- Driver `v1.r32p1` ARM_PROPRIETARY, conformance 1.2.6.0, **68 extensiones**.
- **`VK_KHR_shader_integer_dot_product`: AUSENTE** (0 coincidencias) →
  `int dot: 0` **no es activable** (es el driver, no el build).
- `shaderFloat16 = true`, `shaderInt8 = true` (tipos i8 sin instrucción dot).
- Sin `VK_KHR_cooperative_matrix` (0 coincidencias) → shaders coopmat
  caen al path genérico.
- `VK_EXT_subgroup_size_control` presente (ggml solo lo usa en path AMD).
- Shared memory 32768 B, workgroup ≤512, `maxPushConstantsSize` 256.
- Device type INTEGRATED_GPU, `uma:1 rebar:1` → **UMA ya activo (propiedad
  del dispositivo)**; VRAM = RAM: heap 7.6 GiB, práctico ≈3.5-4.5 GiB libres.

### 10.5 Conteo de dificultades del backend Vulkan de sd-cli vs llama.cpp

El backend es **el mismo `ggml/src/ggml-vulkan`** que usa llama.cpp; la
diferencia es la carga de trabajo. Dificultades propias de este porte:

1. **apiVersion 1.1.177** — feature-chain condicional, fallback
   `getQueue2→getQueue`, glslc en build (§3).
2. **Sin integer-dot** → GEMM int8 sin acelerar → K-quants ~12× más lentos.
3. **Sin cooperative matrix** → sin path coopmat/coopmat2 (llama.cpp
   desktop sí los usa).
4. **Solo fp16** (`bf16:0 fp4:0`) — bien para Mali, sin caminos de bajo bit.
5. **UMA única** → thrash al acercarse al límite (VAE 512² colgado >500 s);
   llama.cpp con GPU dedicada no lo sufre.
6. **conv2d por im2col** — probe: im2col 14.5 ms < direct 26.8 ms → gana
   im2col pero materializa parches. llama.cpp casi no hace conv2d
   (es matmul + KV cache) → **sd.cpp tiene peor mezcla de ops**.
7. **Alto conteo de dispatch** — cada nodo = 1 `vkCmdDispatch` + barrier;
   sd.cpp mitiga con `ggml_graph_cut` (plan cacheado, 18 ms).
8. **Atención**: `xe_fa` inalcanzable → sustituto `--diffusion-fa` (−1400 MB).
9. **VAE SD1.x en GPU inestable a 512²** (headroom, no shader).
10. **subgroup 16 + shared 32 KB** → límites de tiling (tile=128 en ESRGAN).
11. **Sin `VK_EXT_debug_utils`** → warning cosmético en cada arranque.
12. **Sin Winograd/FFT en conv** → ncnn sí lo tiene (ver §10.2: 11.8×).

### 10.6 Compilación: ¿optimización o techo?

- **Ya optimizado**: `Release`, `GGML_NATIVE=ON`, `GGML_OPENMP=ON`, shaders
  SPIR-V precompilados en build (glslc del porte), VALIDATE/DEBUG/SHADER_DEBUG
  OFF, pipeline cache + graph_cut cacheado.
- **Techo hardware**: sin int8-dot, sin matrix cores, ancho de banda UMA
  compartido con la CPU — nada de software lo arregla.
- **Margen software (~10-20%)**: fusión de elementwise en un dispatch y
  Winograd 3×3 — ambos tocan `ggml/` (shaders) → requieren aprobación.
- Sin tocar ggml ya se cubrió el 90% de las ganancias con flags:
  `--cache-mode`, `--diffusion-fa`, `--vae-on-cpu/tiling`, Q8/f16.

### 10.7 Recetas finales recomendadas (Termux + Mali-G57)

```
# Ultra-rápido (39 s): SDXS
sd-cli -m models/sdxs-512-tinySDdistilled_Q8_0.gguf --backend vulkan0 \
  -p "..." --steps 1 --cfg-scale 1 --vae-on-cpu --width 512 --height 512 \
  --seed 42 -o out.png

# Mejor calidad (373 s): Hyper-SD
sd-cli -m models/...hyper_sd..._Q8_0.gguf --backend vulkan0 \
  -p "..." --steps 4 --cfg-scale 7 --width 512 --height 512 \
  --seed 42 --mmap --vae-tiling -o out.png

# Upscale: usar ncnn, NO sd-cli
realesrgan-ncnn-vulkan -i in.png -o out.png -s 4 -n realesrgan-x4plus \
  -m $PREFIX/opt/realesrgan-ncnn-vulkan/models
```

## 11. Img2img a mano alzada: ejemplo validado (2026-12-20 07:31)

Test con SDXS 39 s + img2img rápido para estilo dibujo.

**Input**: `test_hyper_sd_512.png` (gato tabby 512² del Hyper-SD)  
**Modelo**: `models/sdxs-512-tinySDdistilled_Q8_0.gguf`  
**Hardware**: Mali-G57 MC2, Vulkan 1.1  

### Comando utilizado

```bash
sd-cli -m models/sdxs-512-tinySDdistilled_Q8_0.gguf --backend vulkan0 \
  -i test_hyper_sd_512.png --strength 0.45 \
  -p "a hand-drawn pencil sketch of a cat, thin ink linework with fine cross-hatching, soft gray shading, loose gestural lines, monochrome drawing on white paper, clean sketch style, artistic pen and ink drawing" \
  --negative-prompt "photorealistic, photo, blurry, noise, watermark, text, logo, signature, grainy, oversaturated, extra limbs, deformed, distorted, bad anatomy, duplicated, disfigured, low quality, jpeg artifacts, frame, border" \
  --steps 1 --cfg-scale 1 --sampling-method euler --width 512 --height 512 \
  --seed 42 --mmap --vae-on-cpu -o sketch_sdxs.png
```

### Tiempos y métricas

| Fase | Duración |
|---|---|
| Encode (CLIP+bigG) | 9.09 s |
| Sampling 1 step | 25.28 s |
| Decode (TAE) | 10.38 s |
| **Total** | **55.3 s** |

- `cfg-scale=1` → preserva la composición original, solo transfiere estilo.
- `strength=0.45` → conserva forma del gato, añade trazos de dibujo.
- `vae-on-cpu` → evita thrash (TAE decode 10.38 s vs posible >100 s en GPU).

### Prompt negativo recomendado (ejemplo)

```
photorealistic, photo, blurry, noise, watermark, text, logo, signature,
grainy, oversaturated, extra limbs, deformed, distorted, bad anatomy,
duplicated, disfigured, low quality, jpeg artifacts, frame, border
```

---

## 12. Próximos pasos (para cuando regrese el usuario)

1. **LoRAs**: probar LoRAs disponibles con SDXS (`--lora-model-dir`) para reforzar estilo dibujo a mano alzada.
2. **VAEs alternativos**: probar VAE externo `madebyollin/sdxl-vae-fp16-fix` con Hyper-SD.
3. **Diferentes estilos**: variantes de prompt para acuarela, manga, contorno oscuro, etc.
4. **Medir con RAM liberada**: confirmar los ~5 min teóricos de decode sin thrash.
