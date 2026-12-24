# Sesión clave: evaluación de NitroFusion / SDXS en stable-diffusion.cpp (Vulkan, Termux)

**Fecha:** 2026-12-21 · **Repo:** stable-diffusion.cpp @ `532d2c15` (`master-1106-532d2c1`)
**Entorno:** Termux/Android, Mali-G57 MC2, backend Vulkan 1.1 (parcheado, ver `backup-vulkan/INFORME-vulkan-1.1.md`)
**Objetivo:** evaluar los modelos NitroFusion (NitroSD-Vibrant / NitroSD-Realism) y SDXS,
determinar requisitos de codificadores de texto, coste real en GGUF y rendimiento por
fase (conditioning / muestreo / decode VAE) sobre este hardware.

> Informe de sesión: hallazgos, comandos exactos, tiempos medidos y conclusiones.
> Pensado como referencia para repetir la evaluación y como base de la fase de
> autoconversión safetensors → GGUF (pendiente).
>
> **Fase 2 (mismo día):** CPU vs GPU, variables `GGML_VK_*`, hilos `-t`,
> Vulkan loader genérico vs Android, y SDXL-Turbo Q8 con `GGML_VK_DISABLE_ASYNC`
> → ver §9–§13.

---

## 1. Entorno

| | |
|---|---|
| Device | Mali-G57 MC2 · `fp16: 1` · `bf16: 0` · `fp4: 0` · `int dot: 0` · `matrix cores: none` · warp 16 · shared mem 32768 |
| Vulkan | apiVersion 1.1.177 (build parcheado a 1.1) |
| VRAM | free 7713 MiB / budget 7201 MiB |
| RAM | free ~3673 MiB / params budget 1625 MiB |
| Binario | `build-vulkan/bin/sd-cli` |
| Auto-fit | `--backend "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0"` |
| Storage | 229 G totales, 152 G libres |

**Limitaciones detectadas del device (relevantes para todo lo demás):**

- `int dot: 0` → sin integer dot products acelerados. Según `docs/guides/int8_convrot.md`,
  los kernels INT8/convrot de Vulkan **requieren** packed INT8 dot products; sin ellos
  el backend cae a CPU. Todo el cómputo va en fp16.
- `matrix cores: none` → sin WMMA/Cooperative Matrix.
- Probe `conv2d direct`: `im2col 18.755 ms` vs `direct 36.177 ms` → elige **im2col**.
  ⚠️ El probe usa dos formas pequeñas por dimensión (**`docs/development/backend_probe.md`**),
  no representa el caso real de 512².
- Probe flash attention: `auto → off (probe time budget exhausted)`.

---

## 2. Modelos y pesos

| Archivo | Tamaño | Estado |
|---|---|---|
| `models/nitrosd-vibrant_q4_0.gguf` | 2 598 131 648 B | **eliminado** al cierre de la sesión (decisión del usuario) |
| `models/nitrosd-vibrant_q8_0.gguf` | 4 107 671 776 B | **nuevo** (fase 2, desde `Download/`) — **modelo ganador (H18)** |
| `models/sdxl-turbo/sd_xl_turbo_1.0.q8_0.gguf` | 4 098 988 672 B | preexistente — **modelo ganador de la fase 2** (ver §9) |
| `models/nitrosd-realism_q4_0.gguf` | 2 598 131 648 B | **eliminado** en esta sesión |
| `models/vae/taesdxl.safetensors` | 9 793 292 B | **descargado** (nuevo) |
| `models/sdxs-512-tinySDdistilled_Q8_0.gguf` | — | preexistente |
| `models/sdxs-09/sdxs09_q8_0.gguf` | — | preexistente |

**GGUF todo-en-uno de mrfatso (`mrfatso/NitroFusion-GGUF`):** q4_0 = 2 598 131 648 B,
f16 = 6 938 053 280 B. Incluye **CLIP-L + CLIP-G + VAE `sdxl-vae-fp16-fix`** → se carga
con `-m` directo, sin `--clip_l`/`--clip_g` (la receta `nitrosd-realism` no declara esos slots).

**Descarga TAE (nuevo en esta sesión):**

```sh
mkdir -p models/vae
curl -L -o models/vae/taesdxl.safetensors \
  https://huggingface.co/madebyollin/taesdxl/resolve/main/diffusion_pytorch_model.safetensors
```

134 tensores, nombres `decoder.layers.*` → **coinciden exactamente** con los que espera
`TinyImageAutoEncoder` (`src/model/vae/tae.hpp`), carga sin conversión de nombres.

> ⚠️ `docs/models/taesd.md` **no lista taesdxl** (solo TAESD SD1.x, TAEHV Wan, TAEQI2.1
> Qwen), pero funciona: la arquitectura `TinyImageAutoEncoder` usa `z_channels = 4` para
> SDXL igual que para SD1.x; solo cambian los pesos. **Documentación a corregir/agregar.**

---

## 3. Comandos ejecutados (todos con `sd-cli`)

**T1 — Vibrant 256² (1 paso) → ✅ éxito**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-vibrant_q4_0.gguf \
  -p "blue sports car in a garage" \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 500 -W 256 -H 256 --seed 42 \
  -o models/nitro_vibrant_car.png
```

**T2 — Realism 256² (1 paso) → ❌ abstracto**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-realism_q4_0.gguf \
  -p "blue sports car in a garage" \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 250 -W 256 -H 256 --seed 42 \
  -o models/nitro_realism_car.png
```

**T3 — Realism 256² (2 pasos, prompt detallado + negativo) → ❌ abstracto**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-realism_q4_0.gguf \
  -p "photorealistic blue sports car parked inside a modern garage, dramatic lighting, glossy paint reflections, concrete floor, tools on the wall, golden hour sunlight through open door, sharp details, 8k, high quality photograph, canon eos r5, 35mm lens" \
  -n "blurry, low quality, deformed, cartoon, painting, drawing, abstract, text, watermark, logo, oversaturated, ugly, distorted, grainy" \
  --steps 2 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 250 -W 256 -H 256 --seed 42 \
  -o models/nitro_realism_car2.png
```

**T4 — Realism 512² (2 pasos, VAE en Vulkan) → ❌ abstracto + colapso de tiempo**

```sh
# mismos flags que T3, solo cambia: -W 512 -H 512 -o models/nitro_realism_512.png
```

**T5 — Realism 512² (1 paso, VAE en CPU + tiling + mmap) → ❌ abstracto, pero 3× más rápido**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-realism_q4_0.gguf --mmap \
  -p "<prompt detallado de T3>" -n "<negativo de T3>" \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 250 -W 512 -H 512 --seed 42 \
  --backend vae=cpu --vae-tiling --vae-tile-size 256 \
  -o models/nitro_realism_512_cpuvae.png
```

**T6 — Vibrant 512² (1 paso, TAE) → ❌ imagen deformada**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-vibrant_q4_0.gguf --mmap \
  --taesd models/vae/taesdxl.safetensors \
  -p "<prompt detallado de T3>" -n "<negativo de T3>" \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 500 -W 512 -H 512 --seed 42 \
  -o models/nitro_vibrant_512_tae.png
```

**T7 — CONTROL: Vibrant 256² (1 paso, TAE) → ✅ éxito, imagen nítida**

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-vibrant_q4_0.gguf --mmap \
  --taesd models/vae/taesdxl.safetensors \
  -p "<prompt detallado de T3>" \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 500 -W 256 -H 256 --seed 42 \
  -o models/nitro_vibrant_256_tae.png
```

---

## 4. Resultados medidos

| # | Modelo | Res | Pasos | VAE | Sampling | Decode VAE | **Total** | Imagen |
|---|---|---|---|---|---|---|---|---|
| T1 | Vibrant | 256² | 1 | full (GPU) | 34.15 s | 84.81 s | **150.55 s** | ✅ carro azul |
| T2 | Realism | 256² | 1 | full (GPU) | 34.24 s | 81.56 s | **146.87 s** | ❌ abstracto |
| T3 | Realism | 256² | 2 | full (GPU) | 70.94 s | 82.33 s | **186.30 s** | ❌ abstracto |
| T4 | Realism | 512² | 2 | full (GPU) | 244.43 s | **1220.53 s** | **1496.88 s** | ❌ abstracto |
| T5 | Realism | 512² | 1 | **CPU+tiling** | 126.55 s | **362.70 s** | **522.45 s** | ❌ abstracto |
| T6 | Vibrant | 512² | 1 | **TAE (GPU)** | 122.48 s | **44.08 s** | **199.41 s** | ❌ deformado |
| T7 | Vibrant | 256² | 1 | **TAE (GPU)** | 33.91 s | **2.20 s** | **69.69 s** | ✅ carro nítido |

*Conditioning (CLIP) fijo en 31–33 s en todas las ejecuciones. Carga de tensores 1–5 s.*

### Desglose de tiempos por fase

| Fase | 256² | 512² | Escala |
|---|---|---|---|
| Conditioning (CLIP-L+G) | ~31 s | ~33 s | constante |
| Muestreo UNet (1 paso) | 34 s | 122 s | **×3.6** (4× píxeles) |
| Decode VAE completo (GPU) | 82–85 s | **1220 s** | **×15** ← colapso |
| Decode VAE completo (CPU+tiling) | — | 362 s (9 tiles × 43 s) | — |
| Decode **TAE** (GPU) | **2.20 s** | **44.08 s** | ×20 |

---

## 5. Hallazgos clave

### H1 — El cuello de botella es el decode del VAE, no el UNet
A 512² el VAE completo en GPU tarda **1220 s** de un total de 1497 s (81 %). El UNet
(muestreo) solo son 244 s. Cualquier mejora de tiempos debe atacar primero el VAE.

### H2 — El VAE completo colapsa superlinealmente en Mali (×15 de 256² a 512²)
82 s → 1220 s con solo 4× píxeles. El UNet escala ×3.6 (esperado ≈ ×4). Síntoma
compatible con el camino `im2col` elegido por el probe (que midió formas pequeñas)
y con presión de memoria/swap. **Sin confirmar la causa raíz.**

### H3 — TAE es 27× más rápido que el VAE completo y su escalado es correcto
- 512²: 1220 s → **44.08 s** (×27)
- 256²: 84.81 s → **2.20 s** (×38)
- Peso: **4.67 MB** (TAE) vs 159.68 MB (VAE completo)
- **Control T7 descarta error de escalado**: a 256² el TAE produce imagen nítida y
  con colores correctos → la deformación de T6 (512²) es de **composición del modelo**,
  no del decodificador.

### H4 — VAE en CPU con tiling es 3.4× más rápido que VAE en GPU a 512²
1220 s → 362 s (`--backend vae=cpu --vae-tiling --vae-tile-size 256`). Confirma la
receta "GPU hace compute / CPU hace VAE". El coste de 43 s por tile de 256² en CPU
sigue siendo alto: el VAE de SDXL es pesado (5 convs de 128–512 canales).

### H5 — NitroSD-Realism nunca compone sujeto en ninguna configuración probada
256²/512², 1–2 pasos, prompt simple/detallado, con/sin negativo, VAE GPU/CPU/TAE:
**siempre abstracto**. Vibrant sí compone a 256² (T1, T7). Realism requiere 1024²
(nativo de la receta) → descartado para este hardware.

### H6 — `--cfg-scale 1` anula el prompt negativo
Con CFG deshabilitado no hay rama condicional/negativa → `-n` no tiene efecto.
Las pruebas T3–T6 con negativo en realidad no lo usaron. Repetir con `cfg ≥ 1.5`
si se quiere evaluar el efecto del negativo.

### H7 — SDXS es rápido porque usa `AutoEncoderTiny`, no `AutoEncoderKL`
`docs/models/distilled_sd.md`: SDXS elimina bloques del U-Net **y** sustituye el VAE
por un autoencoder ajustado. Esto coincide exactamente con H3: el ahorro de tiempo de
SDXS viene en gran parte del VAE, no solo del UNet. La receta `sdxs.json` confirma
`cfg 1 / steps 1 / 512²` **sin** `shifted_timestep`.

### H8 — Comparativa de recetas (`examples/server/recipes/`)

| Receta | scheduler | shift | steps | cfg | nativo | TAE slot |
|---|---|---|---|---|---|---|
| `nitrosd-realism` | sgm_uniform | **250** | 1 | 1 | 1024² | sí (`tae`) |
| `sdxl-turbo` | default | **sí** | 1 | 1 | 512² | sí (`tae`) |
| `sdxs` | default | — | 1 | 1 | 512² | no (vae) |
| `sd-turbo` | euler / discrete | — | 1 | 1 | 512² | sí (`tae`) |

- **Vibrant usa `--timestep-shift 500`, Realism `250`** (flag en `examples/common/common.cpp`,
  gate SDXL-only en `src/pipeline/request.cpp:383`).
- El `shifted_timestep` **no es exclusivo de NitroFusion**: `sdxl-turbo.json` también lo declara.
- NitroFusion **no tiene versión propia** en el código → se detecta como `VERSION_SDXL`.

### H9 — SDXS no es un "LQ build"
Detectado como `VERSION_SDXS_512_DS` / `VERSION_SDXS_09`; UNet distilado one-step que
usa **solo CLIP-L** (sin T5) + TAE. Ver `src/model/integrations/sd.cpp`,
`docs/models/distilled_sd.md`.

### H10 — Pendiente: autoconversión safetensors → GGUF
Recomendación registrada: `-M convert` sobre `nitrosd-vibrant_comfyui.safetensors`
(6 938 041 758 B = UNet+CLIP-L+CLIP-G+VAE) con
`--type q4_0 --tensor-type-rules "conditioner=f16,first_stage_model=f16"`.
No ahorra peso total (~3.4 GB vs 2.6 GB del GGUF de mrfatso), pero permite controlar
el tipo por componente (mantener VAE/encoders en fp16 → ver H3).

---

## 6. Diagnóstico del hardware (por qué SDXS "va fino" y el resto no)

| Factor | Mali-G57 | Efecto |
|---|---|---|
| `int dot: 0` | sin INT8 acelerado | convrot/INT8 caen a CPU; todo fp16 |
| `matrix cores: none` | sin WMMA | GEMM en fp16 estándar |
| `fp16: 1` | soportado | vía principal de cómputo |
| Probe conv | eligió `im2col` (formas pequeñas) | posible causa de H2 |
| Probe FA | `off (budget exhausted)` | sin flash attention |
| VRAM 7.2 G budget | DiT 1878 + Cond 439 + VAE 159 MiB | cabe todo en GPU |

**Observación de sesión:** el patrón "más píxeles = peor de forma superlineal" sugiere
que el driver/compilador de shaders no degrada bien con el tamaño de tensor. Pendiente
de verificar con `--conv-direct on` (fuerza conv directo) frente al `auto` actual.

---

## 7. Próximos pasos

1. **Fase 2:** autoconversión safetensors → GGUF propio (H10).
2. Probar `--conv-direct on` a 512² para verificar H2 (si el directo gana a tamaño grande,
   el probe está mal calibrado → candidato a issue upstream).
3. Evaluar `cfg ≥ 1.5` para que el prompt negativo surta efecto (H6).
4. Investigar por qué Vibrant compone a 256² pero no a 512² (T6) — posible interacción
   shift/resolución.
5. Agregar **taesdxl** a `docs/models/taesd.md` (falta en la tabla).
6. ~~Idea experimental del usuario sobre Termux y carga de GPU~~ → **resuelta en §9–§12**.

---

## 8. Archivos de esta sesión

| Ruta | Descripción |
|---|---|
| `models/nitro_vibrant_car.png` | T1 ✅ Vibrant 256² |
| `models/nitro_vibrant_256_tae.png` | T7 ✅ control TAE 256² |
| `models/nitro_vibrant_512_tae.png` | T6 ❌ deformado 512² |
| `models/vae/taesdxl.safetensors` | TAE descargado (9.8 MB) |
| `backup-vulkan/` (storage compartido) | backup de binarios, parches, logs e informes |

---

# Fase 2 — CPU vs GPU, variables GGML, hilos, loader y Turbo Q8

> Continuación de la misma sesión (2026-12-21). Motivada por
> `models/idea_experimental.txt` (dudas del usuario sobre Termux, drivers GPU,
> llvmpipe/virgl y el Vulkan loader).

## 9. Verificación: ¿el binario usa la GPU real o cae a software?

**Respuesta: GPU real. Descartados llvmpipe/swiftshader/ANGLE/virgl.** Evidencia:

1. **Dependencias de `sd-cli`** (`readelf -d`): solo `libc, libm, libdl, libvulkan.so,
   libc++_shared` → **no linka** `libGL`, `libEGL`, `libGLESv2` ni ANGLE. Las rutas
   virgl/gallium/ANGLE (paquetes `angle-android`, `mesa-vulkan-icd-virtio`,
   `termux-x11`, instalados) **no afectan a sd-cli** — son de OpenGL ES.
2. **`$PREFIX/lib/libvulkan.so` → symlink a `/system/lib64/libvulkan.so`** (loader
   Vulkan de Android/AOSP). Ese loader **ignora `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`**
   (verificado empíricamente: apuntándolo a un ICD inexistente sigue saliendo Mali) —
   usa el namespace de drivers de Android (`android::GraphicsEnv` → `/vendor/lib64`).
3. **Device reportado:** `Mali-G57 MC2`, `driverID = DRIVER_ID_ARM_PROPRIETARY`,
   `driverInfo = v1.r32p1-...`, `conformanceVersion 1.2.6.0`.
4. `find / -iname "*llvmpipe*" -o -iname "*swiftshader*"` → **cero resultados**.
5. El ICD `virtio_icd.aarch64.json` (paquete mesa-vulkan-icd-virtio) **está instalado
   pero nunca se carga** — el loader de Android no lo lee.

**Variables de entorno relevantes del proyecto** (verificadas en el código):

| Var | Efecto | Línea |
|---|---|---|
| `SD_VK_DEVICE=<n>` | selecciona device Vulkan | `src/core/ggml_extend_backend.cpp:728` |
| `SD_MMAP_FLAGS` | flags de mmap | `src/core/util.cpp:226` |
| `GGML_DISABLE_VULKAN` | apaga backend | `ggml/src/ggml-backend-reg.cpp:131` |
| `GGML_VK_*` (40+) | tuning Vulkan | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` |

No hay `OMP_NUM_THREADS`: ggml usa su propio pool de hilos (`-t/--threads` de sd-cli).

## 10. Test decisivo: CPU le gana a GPU

**T8 — Vibrant 256² en `--backend cpu`** (mismo prompt/seed que T1):

```sh
./build-vulkan/bin/sd-cli -m models/nitrosd-vibrant_q4_0.gguf --backend cpu \
  -p "<prompt detallado>" --steps 1 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 500 -W 256 -H 256 --seed 42 -o models/nitro_vibrant_256_cpu.png
```

| Fase | CPU | GPU Vulkan0 | Ganador |
|---|---|---|---|
| Conditioning | **7.79 s** | 31.55 s | CPU ×4.1 |
| Muestreo | **17.44 s** | 33.91 s | CPU ×1.9 |
| Decode VAE | **33.35 s** | 82–85 s | CPU ×2.5 |
| **Total** | **58.72 s** | 150.55 s | **CPU ×2.6** |

### H11 — El driver Vulkan de este Mali es más lento que los 8 cores ARM

La GPU **sí trabaja** (§9), pero la ruta Vulkan está mal servida para este workload:
`int dot: 0`, `matrix cores: none`, conv por `im2col`, FA solo con flag. El cuello es
**el driver del fabricante**, no ggml. **Corrige H4:** "GPU hace compute / CPU hace VAE"
→ en este dispositivo **todo en CPU** es mejor (T5 dio 522 s a 512²; CPU puro habría
dado ~250 s estimados). ncnn (11.8× en upscale) prueba que la GPU da más de sí con
buenos kernels (winograd/fusión) — el hardware no es el problema, la ruta sí.

## 11. Ronda de variables `GGML_VK_*` (Vibrant 512², TAE)

| Corrida | Variable | Sampling | Decode | Total |
|---|---|---|---|---|
| control | — | 126.79 s | 74.08 s | 233.20 s |
| nodes1000 | `MAX_NODES_PER_SUBMIT=1000` | 122.80 s | 73.06 s | 227.79 s |
| nodes3000 | `MAX_NODES_PER_SUBMIT=3000` | 121.31 s | 73.47 s | 227.58 s |
| suballoc256 | `SUBALLOCATION_BLOCK_SIZE=256M` | 124.32 s | 72.87 s | 227.97 s |
| **noasync** | **`GGML_VK_DISABLE_ASYNC=1`** | 123.83 s | **60.38 s** | **215.66 s** |

### H12 — `GGML_VK_DISABLE_ASYNC=1` es la única variable con señal

−19% en decode (512²) y confirmado luego en §13 con Turbo (−8.8% total). Descartados:
`MAX_NODES_PER_SUBMIT` (100→3000: ruido), `SUBALLOCATION_BLOCK_SIZE` (1G→256M: ruido),
`GGML_VK_ENABLE_MEMORY_PRIORITY` (**el driver no expone `VK_EXT_memory_priority`** →
no-op), `GGML_VK_REUSE_BUFFERS` (**inútil en UMA**: `buffer_cache_enabled` exige
`!device->uma` en `ggml-vulkan.cpp:17547` y el Mali es `eIntegratedGpu` →
**hallazgo candidato a issue upstream**: las GPUs integradas móviles pierden el buffer
cache sin posibilidad de reactivarlo por env var).

### H13 — El presupuesto del probe de FA está hardcodeado y no es ajustable

`BackendProbeOptions::time_budget_ms = 1000` (`src/core/probe/backend_probe.h:14`),
**sin flag CLI ni env var** → en Mali el probe siempre agota el presupuesto y FA se
apaga en `auto`. (FA funciona con `--flash-attn on` explícito: 12/12 PASS.)

### H14 — El probe de conv mide formas que no representan 512²

`src/core/probe/conv_direct.cpp:71` prueba `{32,64}` y `{16,128}` → elige `im2col`.
**Sospechoso directo del colapso ×15 del VAE (H2)** → candidato a issue upstream.

### H15 — El thermal domina toda medición

Serie temporal con idéntico comando CPU: 58.72 s (frío) → 75–83 s (tras rondas) →
**95.34 s** (2 núcleos a 1.085 GHz de 2.0). **Degradación ×1.6 por calor.** Toda
comparación entre runs de sesiones distintas sin control térmico es inválida.

## 12. Ronda `-t` (hilos CPU) y Vulkan loader

**`-t` sin efecto medible** (ronda a ~76–83 s, no monótona: `-t 8` 75.85 < `-t 4` 76.48 <
`-t 2` 77.88 < `-t 6` 82.83 → ruido). El VAE en CPU no escala con hilos (45–46 s en
2/4/6/8 hilos) → es **memory-bound**, no compute-bound. Orden de importancia medido:
**elección CPU/GPU (×2.6) > thermal (×1.6) > `-t` (nulo) > env vars GGML_VK (≤19%)**.

### H16 — Vulkan loader genérico: funciona pero no mejora (A/B = empate)

Hipótesis del usuario (`idea_experimental.txt`): probar el loader genérico de Khronos
con el ICD del driver del fabricante en vez del loader de Android. **Probado sin
instalar nada** (debs extraídos en `usr/tmp/opencode/vkinspect/`, `LD_LIBRARY_PATH`
+ `VK_DRIVER_FILES`):

- `vulkan-loader-generic` 1.4.369 + `pipetto-crypto-vulkan-icd-wrapper` (expone el
  driver Android como ICD genérico vía `adrenotools`/`GraphicsEnv`) → **carga la Mali
  real**: `deviceName = Wrapper(Mali-G57 MC2)`, `DRIVER_ID_ARM_PROPRIETARY` v1.r32p1.
- `sd-cli --list-devices` arranca con esa ruta (mismas capacidades: `fp16:1, int dot:0`).
- **A/B intercalado (4 corridas, Vibrant 256²):** genérico 142.67/142.86 s vs Android
  144.40/144.17 s → **~1%, ruido**. Mismo driver ARM por debajo → sin ganancia.
- **Recomendación: quedarse con el loader Android actual** (el genérico añade
  dependencias y `Conflicts: vulkan-loader-android`). Único beneficio marginal:
  `VK_EXT_debug_utils` (hoy ausente → warning en cada arranque).
- **Backup de la config previa:** `backup-vulkan/loader-config/config-actual.txt`
  (symlink, ICDs, capas, vulkaninfo, NEEDED de sd-cli, paquetes). Restauración:
  `apt install vulkan-loader-android`.

## 13. SDXL-Turbo Q8 + `GGML_VK_DISABLE_ASYNC=1` (256², prompt ray matching)

```sh
GGML_VK_DISABLE_ASYNC=1 ./build-vulkan/bin/sd-cli \
  -m models/sdxl-turbo/sd_xl_turbo_1.0.q8_0.gguf \
  --taesd models/vae/taesdxl.safetensors \
  -p "photorealistic blue sports car in a modern garage, ray matching global
      illumination, physically accurate light transport, ray traced reflections
      on glossy paint, caustic light patterns on concrete floor, soft shadows with
      ray matched contact occlusion, volumetric god rays through open door, path
      traced global illumination, sharp details, 8k, canon eos r5, 35mm lens" \
  --steps 1 --cfg-scale 1 --scheduler ays -W 256 -H 256 --seed 42 \
  -o models/turbo_256_async_off.png
```

| Fase | **async-off** | async-on (control) |
|---|---|---|
| Conditioning (CLIP-L+G) | 46.88 s | 49.42 s |
| Sampling (1 paso) | **44.52 s** | 50.49 s (−11.8%) |
| Decode TAE | 2.21 s | 2.74 s |
| **Total** | **93.65 s** | 102.69 s (**−8.8%**) |

### H17 — Turbo Q8 + async-off + TAE: la receta ganadora de la sesión

- **Imagen ✅ la mejor de la sesión** (junto con T7): nítida, sin artefactos, prompt de
  ray matching bien traducido (god rays, reflejos, sombras de contacto).
- `GGML_VK_DISABLE_ASYNC=1` confirma la señal de §11 en un segundo modelo: el async de
  este driver Mali es overhead puro (no hay cola de transferencias que superponer en UMA).
- Control async-on produce **imágenes visualmente idénticas** → async-off gana en
  tiempo sin coste de calidad (n=1 por celda; señal consistente entre 2 rondas).
- Receta: Q8 (regla del backup: sin int-dot, q4_0 ~4× más lento por FLOP) + `--scheduler
  ays` (nativo de SDXL-Turbo) + `cfg 1` + TAE (2.21 s de decode).

### Sobre prompts más específicos (sugerencia del usuario)

Registrada como hipótesis de trabajo: **un prompt más específico podría reducir la
carga/delegación de la inferencia**. Evidencia parcial: el conditioning de Nitro no
varió con la longitud (31–33 s fijo en T1 prompt corto vs T3 detallado), y en Turbo
el conditioning es 47–49 s (CLIP-L+G completo, independiente del texto). **No confirmado
ni desmentido**: mediría comparando prompt corto vs largo en Turbo con mismo seed.

## 13b. Vibrant **Q8** vs SDXL-Turbo Q8 — duelo directo (mismas condiciones)

Nuevo modelo: `models/nitrosd-vibrant_q8_0.gguf` (4 107 671 776 B, q8_0;
`Conditioner f16:354|q8_0:359 · Diffusion f16:707|q8_0:973 · VAE f32:124|f16:72|q8_0:52`;
movido desde `Download/` a petición del usuario; el q4_0 anterior fue eliminado).

**Matriz de comparación** — mismo prompt (ray matching), mismo seed 42, 256²,
`--taesd`, `GGML_VK_DISABLE_ASYNC=1`, 1 step / cfg 1 (receta propia de cada modelo):

| Fase | **Vibrant Q8** (`sgm_uniform`+shift 500) | **Turbo Q8** (`ays`) |
|---|---|---|
| Conditioning | 51.12 s | 48.82 s |
| Sampling | 45.59 s | 45.74 s |
| Decode TAE | 2.24 s | 2.22 s |
| **Total** | **99.00 s** | **96.82 s** |

*(Corridas espejo en el mismo bloque térmico, seguidas: Vibrant Q8 → Turbo Q8.
Corrida previa de Turbo en frío: 93.65 s.)*

### H18 — Vibrant Q8 supera en estilo a Turbo Q8 por ~5 s de más

- **Vibrant Q8** (`models/vibrant_q8_256_async_off.png`): contornos nítidos, reflejos
  limpios, rayos volumétricos marcados, cero zonas fundidas. Estilo cinematográfico.
- **Turbo Q8** (`models/turbo_256_async_off.png`): correcto pero con **zonas "derretidas"**
  (espejos, limpiaparabrisas, bordes del capó) — percibido por el usuario y confirmado
  en la revisión visual.
- El derretido de Turbo **no es cuantización** (ambos Q8): es el modelo/scheduler `ays`
  a 1 paso sacrificando detalle fino. NitroFusion con `shift 500` lo preserva.
- Tiempo: empate práctico (+5.7% Vibrant, dentro del ruido térmico).
- **Veredicto de la sesión: receta ganadora = Vibrant Q8 + TAE + async-off + shift 500.**
  Coste: 4.1 GB de modelo (vs 2.6 GB del q4_0).

---

## 15. Ronda de tareas dirigidas (T1–T3)

Plan del usuario (una a la vez, con intervalo de enfriamiento; LoRAs = otra sesión):
img2img anime → conv-direct 512² → pasarela 4 steps + medición htop/adb →
TASK_5 (compute shaders PBR/ray marching, ver `models/TASK_5.md`).

### T1 — img2img foto→anime con SDXS ✅

```sh
GGML_VK_DISABLE_ASYNC=1 ./build-vulkan/bin/sd-cli \
  -m models/sdxs-512-tinySDdistilled_Q8_0.gguf \
  -i models/vibrant_q8_256_async_off.png \
  -p "anime style illustration of a blue sports car in a garage, cel shading, ..." \
  --strength 0.6 --steps 1 --cfg-scale 1 -W 512 -H 512 --seed 42 \
  -o models/t1_sdxs_anime_img2img.png
```

| Fase | Tiempo |
|---|---|
| Conditioning | **3.40 s** (solo CLIP-L) |
| Sampling (512², 1 paso) | 24.60 s |
| Decode TAE | 72.06 s ⚠️ |
| **Total** | **155.43 s** |

- **H19 — El conditioning de SDXS es casi gratis (3.4 s)** vs 47–51 s de SDXL
  (doble CLIP): confirma H9 cuantitativamente (×14).
- ⚠️ El TAE tardó **72 s** en 512² (T6 midió 44 s) — anomalía sin explicar;
  vigilar en T3.
- `--strength 0.6` permitió recomposición (2 carros en vez de 1); para preservar
  composición usar `0.4`.
- El img2img usó el TAE también para **encoding** del init
  (`using TAE for encoding / decoding`).

### T2 — Parque de noche 512² + `--conv-direct on` ⚠️ mixto

```sh
GGML_VK_DISABLE_ASYNC=1 ./build-vulkan/bin/sd-cli \
  -m models/nitrosd-vibrant_q8_0.gguf --conv-direct on \
  -p "night park scene, ..." -n "daylight, sun, ..." \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform --timestep-shift 500 \
  -W 512 -H 512 --seed 42 -o models/t2_park_night_convdirect512.png
```

| Fase | T2 (`conv-direct on`) | Baseline |
|---|---|---|
| Conditioning | 32.31 s | ~33 s |
| Sampling | **171.13 s ❌** | 122.48 s (T6, +40%) |
| Decode VAE **completo**¹ | **327.03 s ✅** | 1220 s (T4, ×3.7) |
| **Total** | 530.55 s | 1496.88 s (T4) |

¹ **Error del operador que resultó útil:** se olvidó `--taesd` → corrió el VAE
full, haciendo sin querir el test de VAE+conv-direct. Imagen nocturna ✅ correcta.

- **H20 — `--conv-direct on` es MALO para el UNet (+40%) y BUENO para el VAE
  (×3.7 estimado):** el probe eligiendo `im2col` estaba **correcto para difusión**;
  la hipótesis "conv-direct arregla H2" queda descartada para sampling pero
  **reformulada para el VAE**. Asignación mixta en prueba:
  `--conv-direct diffusion=off,vae=on` (T2b).
- Nota: la comparación VAE (327 vs 1220 s) es parcialmente confundida — T4 era
  Realism q4_0 con async normal; T2 es Vibrant q8_0 con async-off. Test limpio = T2b.
- `cfg 1` anuló el `-n` (H6) — el negativo no surtió efecto en T2.

**T2b — Test mixto (mismo prompt/seed): `--conv-direct diffusion=off,vae=on`** ✅

| Fase | T2b mixto | T2 (on) | Baseline |
|---|---|---|---|
| Conditioning | 32.45 s | 32.31 s | ~33 s |
| Sampling | **128.34 s ✅** | 171.13 ❌ | 122.48 s (T6) |
| Decode VAE full | **318.78 s** | 327.03 s | 1220 s (T4¹) |
| **Total** | **479.62 s** | 530.55 s | 1496.88 s (T4) |

¹ *Revisión de H2: T4 usaba VAE **q4_0** (Realism) y aquí q8_0/f16 — parte del
"×15" probablemente era **cuantización q4_0 del VAE** (q4_0 conv = ~4× lento
por falta de int-dot), no solo el probe. Reformular H2/H20 en el issue.*

- **H20 confirmada:** `im2col` correcto para UNet (171→128 s al apagar direct),
  `direct` ×3.7 más rápido para VAE full. **Receta nueva:
  `--conv-direct diffusion=off,vae=on`.**
- Imágenes T2/T2b idénticas (mismo seed) → el flag solo toca rendimiento.
- El TAE (44 s) sigue ganando al VAE full even con direct (319 s): `vae=on`
  solo interesa cuando se necesita el VAE completo.

### T3 — Pasarela 512², 4 steps + monitor CPU/RAM ✅

```sh
GGML_VK_DISABLE_ASYNC=1 ./build-vulkan/bin/sd-cli \
  -m models/nitrosd-vibrant_q8_0.gguf --taesd models/vae/taesdxl.safetensors \
  -p "full body fashion photography of an elegant woman wearing a black dress
       walking on a runway, spotlight from above, audience silhouettes, ..." \
  --steps 4 --cfg-scale 1 --scheduler sgm_uniform --timestep-shift 500 \
  -W 512 -H 512 --seed 42 -o models/t3_runway_4steps_512.png
```

| Fase | T3 (4 steps) | 1 step (ref.) |
|---|---|---|
| Conditioning | 32.08 s | ~32 s |
| Sampling | **499.65 s** (124.9 s/step) | 122–128 s/step |
| Decode TAE | 45.44 s | 44 s |
| **Total** | **577.22 s** | ~480 s |

- **Imagen ✅ calidad editorial** — 4 steps dan un salto de calidad claro sobre
  1 step a 512².
- **Steps escalan lineal** (124.9 s/step × 4 = 499.65), sin penalización térmica
  dentro de la corrida (gracias al enfriamiento previo).
- ⚠️ La anomalía "TAE 72 s" de T1 **no se reprodujo** (45.44 s) → era de la
  corrida SDXS/img2img, no del TAE. Cerrado.

**Monitor** (`models/t3_monitor.log`, 1980 líneas, `top -bn1` + `/proc/meminfo` +
frecuencias cada 5 s):

### H21 — Durante sampling en Vulkan la CPU está IDLE; el enemigo es la MEMORIA

| Métrica | Valor |
|---|---|
| %CPU global durante sampling | **`800%idle`, 0%user** — sd-cli a 0–4% CPU |
| %CPU de sd-cli solo en cargas de tensor | 60–176% (breves) |
| RES de sd-cli | 13M → 238M → **4.0G (53.1% RAM)** |
| **MemAvailable mínima** | **~45 MB** ⚠️ |
| Swap | 1.77 → ~1.83–2.0 GB (crecimiento mínimo, **sin thrash** en esta corrida) |
| Frecuencias | cores 0–5 **fijos a 2.0 GHz**; cores 6–7 oscilan **919 MHz–2.05 GHz** |

- La intuición del usuario ("los hilos CPU están activados constantemente"
  en Mediatek) **corresponde al modo `--backend cpu`**, no a Vulkan: en Vulkan
  la CPU solo come en la carga de tensores.
- **La presión de memoria (45 MB libres) sí es real** → respalda la
  observación del usuario de que "la memoria sube y degrada" la imagen:
  con ~0 MB free el sistema hace reclaim y aparece la degradación en
  corridas sucesivas. Más even que el throttling.
- **Los cores 6–7 son los que termalean** (bajan a 919 MHz) — el cluster que
  usa el scheduler para threads auxiliares de ggml.
- `htop` 3.5.3 instalado para inspección manual (TASK_5 §2a).

### T6 — Prueba off-recipe SDXS (lago nocturno): matiz sobre destilados

Petición del usuario: `seed -1`, DPM++ 2M Karras, 256², 4 steps, cfg 4, SDXS.
Diagnóstico en 4 corridas (T6→T6e), control variable:

| # | Steps | CFG | Sampler | Scheduler | Imagen |
|---|---|---|---|---|---|
| T6 | 4 | 4 | dpm++2m | karras | ❌ garbage azul |
| T6b | 4 | 1 | dpm++2m | karras | ❌ garbage marrón |
| T6c | 1 | 1 | dpm++2m | karras | ❌ plano uniforme |
| **T6d** | 1 | 1 | dpm++2m | **nativo/discrete** | ✅ **lago nocturno perfecto** (12.76 s) |
| T6e | 1 | 1 | euler | karras | ❌ plano uniforme |

**H22 — SDXS rechaza `--scheduler karras`; el sampler no importa**
- Dos samplers distintos + karras → el mismo plano marrón; con scheduler
  nativo → imagen perfecta. La incompatibilidad es del **scheduler**, no
  de los steps ni del cfg (T6b vs T6c descartan ambos).
- Los destilados one-step **sí toleran más steps si se respeta su scheduler**
  (matiz de H anterior: el problema no era `--steps 4` per se — T6b con 4
  steps + karras rompe igual que T6c con 1 step + karras).
- `dpm++2m` + scheduler nativo funciona a 1 step con SDXS → **receta nueva
  válida** (T6d): 7.19 s de sampling a 256².
- ⚠️ Ojo con la tentación general: probar samplers/schedulers off-recipe en
  destilados es ciego sin control variable — fueron 5 corridas de 13-53 s
  para aislar 1 flag.

---

## 16. Ronda de LoRAs (T7–T10)

**Descargados a `models/loras/`** (respaldados en
`/storage/emulated/0/backup-vulkan/loras/`, SHA256SUMS = 75):

| Archivo | MB | Estilo | Para |
|---|---|---|---|
| `add_detail_xl.safetensors` | 228.5 | Detail Tweaker XL (nitidez) | cualquiera, sin trigger |
| `gta_ish_sdxl.safetensors` | 228.5 | GTA-ish | SDXS |
| `street_art_sdxl.safetensors` | 170.5 | Street Art/graffiti | Vibrant |
| `black_metal_art_sdxl.safetensors` | 93.1 | black metal (trigger `black-metal-art`, w 0.7) | Turbo |

- ❌ *Paint Splash* de Civitai exige login (401) → sustituido por *Street Art*.
- ❌ *Black Metal* vía API de HF dio 404 → nombre real
  `pytorch_lora_weights.safetensors`.
- Uso: `--lora-model-dir models/loras` + `<lora:NAME:STRENGTH>` en prompt.

### H23 — Los LoRAs SDXL cargan sobre GGUF; SDXS los aplica parcialmente

- **Vibrant (SDXL puro): 0 tensors saltados** → LoRA entra al 100%.
- **SDXS: 12 tensors saltados** (`attn2.to_k/to_v`, dim 768 CLIP-L vs 2048
  SDXL) — **el estilo se aplica igual** porque viaja por los tensores que sí
  encajan (attn1/lineales). Coste: 0.9–1.4 s de `apply_loras` one-shot.
- ⚠️ Bug operador: `head -18` en el pipe de sd-cli mata el proceso (SIGPIPE)
  antes de muestrear → log completo a archivo, sin truncar.

### T7 — Detail Tweaker 1.5 en SDXS (lago 256², control T6d) ✅

| | T6d (control) | T7 (+LoRA) |
|---|---|---|
| Muestra | montañas lisas | **nieve texturizada, estrellas nítidas, más detalle en agua** |
| Sampling | 7.19 s | 7.69 s (+7%) |
| Total | 12.76 s | 14.98 s |

- **Veredicto: entra en la receta anti-borrosa** (fuerza 1.0–1.5, ~0.5 s extra).
- Puntito blanco inferior = artefacto del modelo, aparece con y sin LoRA.

### T8 — GTA-ish 1.0 en SDXS (256², 1 step) ✅

- `models/t8_sdxs_gta.png`: look GTA exacto (contornos bold, neón, palmeras).
- 17.45 s total (sampling 9.55 s). **Dupla GTA+SDXS validada.**

### T9/T9b — Street Art 1.0 en Vibrant: ❌ a 256² (control exculpa al LoRA)

- T9 (con LoRA) y T9b (sin LoRA, mismo seed) → **ambos mush abstracto**.
- **H24 — La familia SDXL (Vibrant/Turbo) necesita ≥512²**: a 256² (4× menos
  píxeles que su nativo 1024²) la composición colapsa con o sin LoRA.
  SDXS sí rinde a 256² (es nativo 512). El duelo H18 a 256² salió bien solo
  porque el prompt era simple.
- **T10 — Street Art a 512² ✅ validado:** `models/t10_vibrant_streetart512.png`
  (letras wildstyle, spray, muro de ladrillo). 0 tensors saltados, LoRA +0.92 s,
  sampling 527.72 s (132 s/step, +5-8% vs baseline 122-125 — parte térmica:
  cores 6-7 arrancaron a 1.17 GHz), TAE 51.42 s, total 613.43 s.
- **T11 ✅ Black Metal 0.7 → Turbo Q8 (512², 1 step, ays):**
  `models/t11_turbo_blackmetal.png` — bosque niebla monocromo alto contraste,
  estilo transferido perfecto. 0 tensors saltados, LoRA +0.41 s.
  cond 31.72 s + sampling 135.55 s + TAE 49.55 s = **217.26 s total**.

### Veredicto de la ronda de LoRAs (4/4 probados)

| LoRA | Modelo | Estado |
|---|---|---|
| Detail Tweaker 1.5 | SDXS | ✅ receta anti-borrosa (+7% sampling) |
| GTA-ish 1.0 | SDXS | ✅ estilo transferido (parcial por CLIP-L) |
| Street Art 1.0 | Vibrant Q8 | ✅ a 512² (❌ a 256² = H24, no del LoRA) |
| Black Metal 0.7 | Turbo Q8 | ✅ 1 step suficiente para el estilo |

**Coste de los LoRAs:** +0.4-1.4 s de carga one-shot + ~0-8% en sampling.
**Regla SDXS:** 12 tensors saltados (attn2 K/V CLIP-L) pero el estilo llega.
**Regla familia SDXL:** probar siempre ≥512² (H24).

---

## 17. Comparativa maestra de tiempos (mejores imágenes)

### 17.1 Tiempos por fase

| # | Imagen | Modelo | Res | Steps | Cond. | Sampling | s/step | Decode | **TOTAL** |
|---|---|---|---|---|---|---|---|---|---|
| T6d ⭐ | Lago nocturno | SDXS Q8 | 256² | 1 | 3.2 s | **7.19 s** | 7.2 | TAE 2.4 s | **12.76 s** |
| T7 | Lago+detail | SDXS Q8 | 256² | 1 | 4.1 s | 7.69 s | 7.7 | TAE 2.2 s | **14.98 s** |
| T8 | GTA | SDXS Q8 | 256² | 1 | 4.3 s | 9.55 s | 9.6 | TAE 2.2 s | **17.45 s** |
| Duelo | Vibrant | Vibrant Q8 | 256² | 1 | ~33 s | — | — | TAE ~2 s | **99.00 s** |
| Duelo | Turbo | Turbo Q8 | 256² | 1 | ~32 s | — | — | TAE ~2 s | **93.65 s** |
| T1 | img2img anime | SDXS Q8 | 512² | 1 | 3.40 s | 24.60 s | 24.6 | TAE 72 s ⚠️ | **155.43 s** |
| T11 ⭐ | Black Metal | Turbo Q8 | 512² | 1 | 31.72 s | 135.55 s | 135.6 | TAE 49.6 s | **217.26 s** |
| T2b | Parque noche | Vibrant Q8 | 512² | 1 | 32.45 s | 128.34 s | 128.3 | VAE full 318.8 s | **479.62 s** |
| T3 ⭐ | Pasarela | Vibrant Q8 | 512² | 4 | 32.08 s | 499.65 s | **124.9** | TAE 45.4 s | **577.22 s** |
| T10 ⭐ | Mural graffiti | Vibrant Q8 | 512² | 4 | 33.32 s | 527.72 s | **132.0** | TAE 51.4 s | **613.43 s** |

### 17.2 Eficiencia normalizada (SDXS vs familia SDXL)

| Métrica | SDXS (0.64 GB) | SDXL-family (3.83 GB) | Ratio |
|---|---|---|---|
| s por megapíxel·step | 94–146 | 476–517 | **×4-5** |
| Conditioning | 3.2–5.5 s | 31.7–33.8 s | **×10** |
| Carga de tensores | ~0.8 s (3 loads) | ~9.3 s (5 loads, VAE 7.0 s) | **×12** |
| VAE full vs TAE (512²) | — | 319 s vs 45 s | **×7** (T4 q4_0: ×27) |
| Fases (T3) | — | cond 5.6% · **sampling 86.6%** · decode 7.9% | — |

### 17.3 Coste de LoRAs (A/B limpio)

| Par | Con | Sin | Overhead |
|---|---|---|---|
| T9 vs T9b (mismo seed) | 169.06 s | 148.32 s | **+14.0%** |
| T7 vs T6d (SDXS) | 7.69 s | 7.19 s | +7.0% |
| T10 vs T3 (512²×4) | 132 s/step | 124.9 s/step | +5.7% |
| Carga one-shot | 0.41–1.36 s | — | despreciable |

### 17.4 Memoria/CPU (monitor T3)

- RSS sd-cli: 13M → **4.0 GB (53.1%)**; VIRT 10-12 GB (mmap).
- **MemAvailable mín 45 MB** ⚠️ → presión real (respalda "degradación" del usuario).
- Swap 1.77→2.0 GB, sin thrash con corridas frías (H15: thrash = ×1.6).
- **%CPU sampling Vulkan: 800% idle, 0%user** (H21) — CPU solo en cargas (60-176%).
- Cores 0-5 fijos 2.0 GHz; cores 6-7 oscilan 0.92-2.05 GHz (termalean).

### 17.5 Resumen ejecutivo

1. Más rápido: **SDXS 256² = 12.8 s** (×47 vs Vibrant 512²×4).
2. Mejor calidad/coste: **Turbo 512² 1-step = 217 s**.
3. Estándar de calidad: **Vibrant 512²×4 ≈ 10 min** (sampling 87%).
4. LoRAs: **+6-14% sampling** — usar siempre.
5. Cuello real: **sampling → memoria (45 MB) → térmica; nunca la CPU** (idle).

---

## 18. Test 01 demos_compute — matmul puro: H11 confirmada

Carpeta `demos_compute/` (plan en su README; `vulkaninfo_full.txt` guardado).
Test 01: matmul tiled FP32/FP16 (512 hilos, k-tile 32) vs CPU, con
**timestamps GPU** (nuevos: `timestampPeriod=76.92 ns/tick`).

### H25 — La GPU Mali usable ≈ 1-1.3 hilos de CPU; empata/pierde con 8 hilos

| | GPU | CPU 1t | CPU 8t | GPU/1t | GPU/8t |
|---|---|---|---|---|---|
| FP32 1024² | 5.72 GFLOP/s | 4.76 | 10.76 | 1.20× | **0.53×** |
| FP32 2048² | 7.26 GFLOP/s | 5.52 | 7.31 | 1.32× | **0.99×** |
| FP16 | ≈ FP32 (sin ganancia) | — | — | — | — |

- **H11 confirmada en el mejor caso posible** (matmul limpio, sin conv, sin
  im2col): aun así la GPU no gana a los 8 hilos CPU. La difusión pierde ×2.6
  porque su workload real (conv → im2col + tráfico memoria + kernels
  muchos-pequeños) es *peor* que este matmul ya de por sí mediocre.
- **FP16 sin aceleración** en este driver (conversiones f32↔f16 anulan todo);
  sin int-dot no hay atajo. `shaderFloat16=true` en features ≠ ejecución rápida.
- **Overhead fijo ≈ 12 ms por dispatch** (importante para kernels pequeños de
  la difusión); a tamaño grande wall ≈ timestamps (~1 ms).
- ⚠️ Gotchas de esta suite: workgroup de 1024 hilos **lo aceptó el driver**
  (límite 512, no conforme) — confiar en `vulkaninfo`, no en que no salga
  error. Y GFLOP/s mal contados si el dispatch no cubre toda la salida.

### Infra de la suite (test 1 — reconocimiento)

- `vulkaninfo` completo en `demos_compute/vulkaninfo_full.txt`: features sin
  usar (subgroups 32, buffer_device_address, timeline_semaphore,
  vulkanMemoryModel, descriptor indexing total, geometry/tessellation,
  transform_feedback, draw_indirect_first_instance, fragment_density_map,
  shaderInt8/16, ASTC_HDR); **1 heap UMA 7.53 GiB** host-coherent (0 staging);
  **`present support=false`** → demos headless; timestamps 64-bit disponibles.
- Toolchain: `glslc` 2026.5, `glslang` 16.7, `spirv-tools`, `vulkan-tools`,
  `vulkan-headers` 1.4.372 ya instalados.

---

## 19. demos_compute — display termux-x11 + Test 02 PBR (H26)

### 19.1 Display (para raster): termux-x11 + virpipe

- `termux-x11` a veces muere overnight → `termux-x11 :0` lo relanza
  (la app puede lanzarse con `am start`, pero el launcher `termux-x11 :0`
  es el que deja el server arriba).
- `virgl_test_server_android` + `GALLIUM_DRIVER=virpipe` → **aceleración
  real en el Mali** (A/B: Ry-dit `demo_gpu_instancing` 50k partículas:
  llvmpipe **4-5 FPS** vs virpipe **39-53 FPS = ×10**).
- Niveles medidos: llvmpipe = GL 4.6/GLES 3.2 (CPU software) ·
  virpipe = GLX compat 2.1 / **GLES 3.1 con compute verificado**
  (dispatch+readback OK). Para demos que piden GL 4.x: `MESA_GL_VERSION_
  OVERRIDE=4.3 MESA_GLSL_VERSION_OVERRIDE=430` (si no: `GLXBadFBConfig`).
- Ry-dit (`~/Ry-dit/target/release`) ya trae **`demo_gpu_instancing`,
  `demo_fsr`, `demo_hud_gpu_fsr_vfx`** → candidatos directos para los
  tests 05/07/08 (ver qué FSR implementa).

### H26 — Raster: la GPU golea a la CPU (×39-114); el compute no (H25)

Test 02 `pbr_demo.c` (GLES 3.1 virpipe, FBO offscreen, 60 frames, wall):

| Config | 🟢 GPU virpipe | 🔴 CPU llvmpipe | Speedup |
|---|---|---|---|
| PBR GGX 512² | 3.02 ms (330 FPS) | 116.90 ms (8.6 FPS) | **38.7×** |
| PBR GGX 1024² | 2.39 ms (418 FPS) | 273.48 ms (3.7 FPS) | **114×** |
| fake lambert 512² | 1.26 ms (794 FPS) | 68.12 ms (14.7 FPS) | **54×** |
| fake lambert 1024² | 2.09 ms (478 FPS) | 126.50 ms (7.9 FPS) | **60×** |

- **Síntesis H11+H25+H26:** la GPU Mali **rasteriza ×40-114 mejor que la
  CPU software, pero su compute (matmul) solo da 1-1.3× un hilo de CPU** →
  el cuello de la difusión es el *camino de compute* (conv/im2col/driver),
  no la GPU en general. PBR real vs fake barato: solo ×1.3-2.4.
- **Gotcha grave:** `GL_EXT_disjoint_timer_query` → `glGetQueryObjectui64vEXT`
  **gira infinito en virgl** (6 h atascado; reproducido). Wall-clock por
  defecto (`PBR_TIMER=1` para forzar).
- **Gotcha EGL:** `eglInitialize` 0x3001 intermitente → reiniciar el server
  virgl antes de cada corrida + reintentar; `setvbuf(_IONBF)` para observar
  progreso en vivo (con eso se diagnosticó en 20 s).
- Imágenes: `demos_compute/pbr_512.png`, `pbr_1024.png`, `fake_512.png`,
  `fake_1024.png` (verificadas visualmente).

---

## 20. demos_compute — Test 03 ray marching (H27)

`raymarch.comp`/`raymarch.cpp`: SDF (suelo+esferas+cajas+toro), sombras
suaves 32 pasos, AO 5 taps, 512², `steps` 64/128/256, timestamps GPU +
CPU réplica verificada píxel a píxel.

### H27 — El compute de la GPU ES fuerte en ALU puro (×15-22), débil en tiling

| steps 512² | GPU | CPU 1t | CPU 8t | GPU/1t | GPU/8t |
|---|---|---|---|---|---|
| 64 | 24.00 ms | 367.78 ms | 112.28 ms | **15.3×** | **4.7×** |
| 128 | 17.09 ms | 368.69 ms | 110.43 ms | **21.6×** | **6.5×** |
| 256 | 18.94 ms | 412.74 ms | 123.83 ms | **21.8×** | **6.5×** |

Verificación GPU vs CPU: **mean 0.0000, max 0.002** (réplica exacta).
Imagen `demos_compute/raymarch_512.png` verificada.

**Síntesis final del trio H11+H25+H27(+H26):**

| Workload | GPU vs CPU | Motivo |
|---|---|---|
| Raster PBR (H26) | **×39-114** | hardware de raster dedicado |
| Ray marching ALU (H27) | **×15-22** | SIMT puro, sin shared-mem ni barriers |
| Matmul tiled (H25) | **×1 (empata)** | shared memory + barriers = punto débil |
| Difusión conv (H11) | **GPU pierde ×2.6** | im2col + tráfico + kernels pequeños ≈ peor que matmul |

→ **La GPU Mali no es débil: es débil en el camino de compute con
tiling/shared-memory que la difusión usa.** Futuras optimizaciones de
stable-diffusion.cpp en Vulkan deberían atacar eso (kernels grandes,
menos im2col, subgroups para reducciones), no "usar más GPU".

---

## 21. demos_compute — Test 04 conv im2col vs direct (H28)

Banco limpio fuera de ggml: conv 3×3 VAE-like (256², cin=32, cout=64,
2.42 GFLOP/ruta), timestamps por fase, réplica CPU verificada.

| Ruta | ms | GFLOP/s | vs A |
|---|---|---|---|
| **A: im2col + GEMM tiled** | **353.4** | **6.84** | **1× gana** |
| B1: direct naive | 2453.3 | 0.98 | ×6.94 |
| B2: direct v2 (1 hilo/elemento) | 1430.9 | 1.69 | ×4.05 |
| B3: direct v3 (ILP 4 acumuladores) | 551.0 | 4.38 | **×1.56** |
| CPU 1 hilo | 34815.6 | 0.07 | A = 98.5× |

Verificación: A exacta (0.00e+00), B3 mean 6.8e-8 ✓.

### H28 — El direct no gana per se; el ×3.7 de H20 es overhead de ggml

- Escalera direct: naive→v2→v3 = ×4.5 de mejora (ILP y paralelismo
  importan), pero **ni el mejor direct (4.38) alcanza al im2col+GEMM (6.84)**.
- GEMM tiled reutiliza operandos en shared memory; el direct re-lee
  entrada/pesos y es latency-bound.
- **Reconciliación con H20:** en ggml, conv-direct (VAE) ganó ×3.7
  (319 s vs 1220 s) — aquí el GEMM equivalente rinde al techo normal
  (6.84 ≈ H25), así que la ventaja de ggml venía del **overhead del
  camino im2col de ggml** (materialización host, copias, kernels
  pequeños), no de la aritmética. → Atacar eso en sd.cpp.
- Gotchas: GEMM k-tile 32 exige K=9·cin múltiplo de 32 (K=72 truncaba
  y fallaba verificación); `out` es palabra reservada en GLSL.

---

## 22. demos_compute — Test 05 GPU instancing (H29)

`inst.vert`/`inst.frag` + `instbench.cpp`: cubo indexado × N instancias
(SSBO + `gl_InstanceIndex`), raster offscreen 512² sin present, 3
estrategias: 1 draw instanced / N draws / N indirectos.

| caso | N | record CPU | GPU | µs/inst |
|---|---|---|---|---|
| **inst** | 1k / 10k / 100k / **1M** | 0.08 / 0.08 / 0.11 / **0.24 ms** | 2.19 / 4.69 / 27.62 / **159.0 ms** | 2.83 / 0.53 / 0.32 / **0.163** |
| draws | 1k / 10k / 100k | 1.49 / 7.41 / **68.12 ms** | 1.66 / 18.27 / **169.3 ms** | 2.97 / 2.06 / 1.82 |
| indir | 10k / 100k / 1M | 8.28 / 73.3 / **684.6 ms** | 10.21 / 159.5 / **1040.7 ms** | 1.34 / 1.81 / 1.24 |

### H29 — Coste de draw: ~1.7 µs GPU + 0.68 µs CPU; instancing = ×10

- **1 draw × N gana siempre**: 1M instancias en 159 ms, **0.163 µs/inst**
  y grabación CPU constante (0.24 ms).
- **N draws** cuesta ~1.7-1.8 µs/draw en GPU **y** 0.68 µs/draw de
  grabación CPU → 6-10× peor (100k draws: 169 ms GPU + 68 ms CPU).
- **Indirectos no arreglan nada** (misma semántica de N draws): 1M = 1041 ms
  GPU (**×6.5** vs instanced) + 684 ms de grabación.
- Fill satura a ~228k píxeles; el cuello es **número de draws**, no fill.
- **Driver:** `multiDrawIndirect` NO soportado en Mali-G57 v1.r32p1.
- **Gotcha medición:** timestamps dentro del render pass no resuelven en
  este driver (ticks basura); usar `TOP_OF_PIPE`/`ALL_COMMANDS` fuera.

---

## 23. demos_compute — Test 06 frame generation (H30)

`fg_scene.vert` + `fg_lerp.vert/frag` (input attachments, mezcla 50/50) +
`framegen.cpp`: render A (t=0), B (t=1), Mid (t=0.5 = referencia real),
lerp (frame generado), readback. 720×1280, 1 submit + waitIdle por fase.

| N | amp | render Mid | **lerp** | ahorro | PSNR lerp | PSNR repetir A |
|---|---|---|---|---|---|---|
| 5k | 0.005 | 3.26 ms | **1.87 ms** | 1.7× | 17.89 dB | 16.01 dB |
| 5k | 0.03 | 3.21 ms | **1.83 ms** | 1.8× | 12.33 dB | 10.99 dB |
| 100k | 0.005 | 53.72 ms | **1.55 ms** | **34.6×** | 19.25 dB | 17.27 dB |
| 100k | 0.03 | 36.99 ms | **1.17 ms** | **31.7×** | 13.37 dB | 11.48 dB |

### H30 — Frame-gen: coste fijo ~1.5 ms; compensa solo si render > ~3 ms; sin motion vectors la calidad es limitada

- **El lerp cuesta siempre 1.2-1.9 ms** (fullscreen, 1 pass) — no escala con
  la escena; el render sí (3.2 → 37-54 ms).
- **Ahorro ×1.7** si renderizar ya es barato, **×31-35** si la escena es
  cara. Umbral práctico: compensa cuando render > ~2× el lerp.
- **Calidad:** el lerp gana siempre a repetir frame (+1.9-2.1 dB), pero
  12-19 dB en absoluto porque **no hay motion vectors** → objetos con
  fantasma doble (`fg_gen.png` vs `fg_mid.png`). Depende del desplazamiento
  por frame (amp 0.005 → ~18-19 dB; amp 0.03 → ~12-13 dB), no de la densidad.
- **Para stable-diffusion.cpp / cualquier frame-gen:** el cómputo no es el
  cuello (1.5 ms); hacerlo *útil* exige motion vectors del G-buffer.

### Gotchas de medición (Test 06)

1. **6 timestamps en un solo command buffer no delimitan fases** en este
   driver: una fase colapsaba a 0.03 ms y su coste aparecía en la siguiente
   → **1 submit + waitIdle por fase** (GPU ≈ wall tras el cambio).
2. **Primer submit tras idle = ~17 ms** de despertar → warmup por fase.
3. **`savePPM` con `W*3` bytes de un buffer `W*4`** → franjas RGBA
   desalineadas (PSNR OK, solo visualización).

---

## 24. demos_compute — Test 09 cambios de estado (H31)

`state.vert`/`state.frag` + `statebench.cpp`: 720×1280, N draws de 1
instancia con push constant siempre (si no, todos pintan el mismo cubo y
el fill falsea la comparación). Rotación de K=8 handles idénticos.

| caso (N=100k) | record CPU | GPU | µs/draw |
|---|---|---|---|
| **base** | 52.66 ms | **152.0 ms** | **1.697** |
| pipe ×8 | 71.52 ms (+36%) | 152.8 ms (**+0.5%**) | 1.682 |
| vbuf ×8 | 80.94 ms (+54%) | 177.0 ms (**+16%**) | 1.978 |
| dset ×8 | 61.19 ms (+16%) | 175.4 ms (**+15%**) | 1.971 |
| dyn por draw | 73.57 ms (+40%) | 170.8 ms (**+12%**) | 1.896 |
| **TODO** | **84.34 ms (+60%)** | **186.6 ms (+23%)** | 2.076 |

### H31 — Los cambios de estado cuestan ≤+23% GPU; el número de draws manda

- **Rotar pipelines = gratis en GPU** (+0.5%, ruido): el driver deduplica
  estado idéntico. Solo cuesta grabación CPU (+0.19 µs/draw).
- **vbuf/dset ≈ +15% GPU** (~+0.25 µs/draw); **dyn state ≈ +12%**
  (~+0.20 µs/draw); **todo junto = +23% GPU / +60% CPU**.
- El coste base **ya era 1.70 µs/draw** = el mismo de H29 → el cuello es
  estructural (nº de draws), no el ordenamiento.
- **Regla práctica:** ordenar estado ahorra ≤0.38 µs/draw; instanciar 10
  objetos en 1 draw ahorra ~15 µs/draw (**×40 más**). Priorizar
  instancing/merge sobre state sorting.

---

## 25. Suite demos_compute — cierre (Tests 00-09) y veredicto H11

FSR 1 / FSR 2.1 (Tests 07-08) **descartados por decisión del usuario**
(2026-12-23: "solo el 06 y el 09"). La suite queda en 8 tests ejecutados.

| Test | Workload | GPU vs CPU | Hallazgo |
|---|---|---|---|
| 00 | vulkaninfo | — | subgroups 32, FP16/INT8, buffer_device_address, descriptor indexing, timeline semaphores, transform feedback sin usar; `timestampPeriod=76.92 ns` |
| 01 | matmul tiled | **×1** | 5.7-7.3 GFLOP/s ≈ 1 hilo CPU (**H25**) |
| 02 | PBR raster | **×39-114** | hardware de raster dedicado (**H26**) |
| 03 | ray marching ALU | **×15-22** | SIMT puro sin shared-mem (**H27**) |
| 04 | conv 3×3 | GPU 98.5× CPU; im2col+GEMM gana ×1.56 | el ×3.7 de ggml = overhead im2col, no aritmética (**H28**) |
| 05 | instancing | 0.16 vs 1.7 µs/obj | ×10; indirectos no ayudan (**H29**) |
| 06 | frame-gen | lerp 1.2-1.9 ms fijo | ×1.7-×34; sin motion vectors no sirve (**H30**) |
| 09 | state changes | ≤+23% GPU | manda el nº de draws (**H31**) |

### Veredicto sobre H11: CONFIRMADO

> **La GPU Mali no es débil: es débil exactamente en el tipo de compute que
> le pone la difusión (tiling + shared memory + barriers).**

Raster ×39-114 → ALU puro ×15-22 → matmul tiled ×1 (empata) → difusión
conv ×0.4 (pierde ×2.6). La degradación es monótona a medida que sube el
uso de shared memory y sincronías.

**Implicación directa para stable-diffusion.cpp:** optimizar en Vulkan
debe atacar *el pipeline de tiling/im2col* (kernels grandes, subgroups
para reducciones, menos materialización intermedia), no "usar más GPU".

### Gotchas transversales (medición en este dispositivo)

1. Timestamps **dentro** del render pass no resuelven → `TOP_OF_PIPE`/
   `ALL_COMMANDS` fuera.
2. Varios timestamps en **un mismo command buffer** no delimitan fases →
   **1 submit + `waitIdle` por fase**.
3. **Primer submit tras idle ≈ 17 ms** (despertar) → warmup por fase.
4. `VkResult` por defecto en helpers = `VK_SUCCESS` → engaña.
5. `VkPipelineShaderStageCreateInfo` tiene campo `flags`.
6. `out` reservado en GLSL; `VK_PIPELINE_BIND_POINT` (no `BINDPOINT`).
7. RGBA→PPM: expandir píxel a píxel, no leer `W*3` seguidos de `W*4`.

---

## 26. Test FP16 decisivo + pico ALU (H32) y estimación revisada de rendimiento

**Contexto:** el usuario preguntó cuánto se ganaría arreglando el pipeline
tiling/im2col y usando las features del driver (¿512 aceptable? ¿1024
alcanzable?). Para responderlo se midió primero la palanca más grande:
**FP16**.

### Qué se cambió (los tests anteriores de FP16 no servían)

- `matmul.cpp`: el device **no habilitaba `VK_KHR_shader_float16_int8`**
  → los shaders `float16_t` corrían en camino indefinido (por eso "FP16 =
  FP32" en la sesión anterior). Ahora se habilita `shaderFloat16` +
  `storageBuffer16BitAccess` y se verifica el SPIR-V con `spirv-dis`.
- Nuevo `matmul_f16io.comp`: I/O y ALU en f16 completo (2 B/elemento).
- Nuevo `alupeak.cpp` + `alucap_f32/f16.comp`: micro-test de **pico ALU**
  (16 cadenas de FMA en registros, sin shared-mem ni barreras), con
  linealidad verificada en `iters` (5.35→53.8→492.6 ms, ×10 exacto).

### Resultados

| Medición | FP32 | FP16 | Ratio |
|---|---|---|---|
| **Pico ALU puro** (3 réplicas) | **114.15 GFLOP/s** | **114.03 GFLOP/s** | **×1.00** |
| matmul N=1024 | **7.10** | 5.57 (ALU f16/IO f32) · 5.92 (f16 completo) | ×0.78-0.83 ❌ |
| matmul N=2048 | **6.40** | 5.17 · 5.60 | ×0.81-0.87 ❌ |

Verificación numérica correcta (err f16 = 1.2-3.3e-2, cuantización de 10
bits esperada). INT8 dot: ext `VK_KHR_shader_integer_dot_product` **ausente**
(Confirmado en `vulkaninfo_full.txt`) → sigue descartado.

### H32 — FP16/INT8 no son palancas; el techo es la calidad de kernel (×16 de margen)

- **FP16 = ×1.00 en pico y ×0.8 en matmul** incluso con el feature
  habilitado y `OpFMul %half` verificado en el SPIR-V → el driver no
  empaqueta a doble velocidad. **Descartado.**
- **INT8 dot = ext ausente** → descartado (2.ª confirmación).
- **La revelación:** pico medido **114 GFLOP/s** vs kernels reales
  **6.4-7.3 GFLOP/s** → los kernels actuales corren al **6% del pico**.
  El hardware tiene **×16 de margen teórico**; el cuello es
  **latencia/occupancy/barreras** (matmul: 2 barreras por tile + cadena
  de acumulación serializada por hilo), no el pico ni la precisión.
- Consistente con H11: ncnn consiguió **×11.8** en upscale con buenos
  kernels → el hardware sí da de sí con kernels propios.

---

## 27. Matriz TAE/VAE — 1-4 pasos × 256²/512² (T12, H33/H34)

**Petición:** "prueba con el taesdxl: puede que existan VAEs más estables en
los modelos que usamos a 1-4 pasos; para 512 quizás con más steps de los que
hemos probado, para 256 también."

`models/tae_matrix.sh` (18 corridas, mismo prompt T3, seed 42, cfg 1):
**A** nitrosd-vibrant q8 + taesdxl 1-4 steps × 256²/512² · **B** control VAE
completo 512²×4 steps (`--conv-direct auto,diffusion=off,vae=on`) ·
**C** SDXS 1-4 steps × 256²/512² (dpm++2m + scheduler nativo = receta T6d).

### Tiempos (sampling / decode TAE / total ≈ otras 33 s incluidas)

| Corrida | sampling | decode | **total** | Imagen |
|---|---|---|---|---|
| vibrant+tae 256²×1 | 41.7 s | 2.8 s | **~78 s** | ✅ |
| vibrant+tae 256²×4 | 129.3 s | 2.8 s | **~166 s** | ✅ |
| vibrant+tae 512²×1 | 126.9 s | 73.9 s | **~234 s** | ✅ (morro algo torcido) |
| vibrant+tae 512²×2 | 250.5 s | 74.8 s | **~359 s** | ✅ |
| vibrant+tae 512²×3 | 370.2 s | 85.3 s | **~489 s** | ✅ excelente |
| vibrant+tae 512²×4 | 481.8 s | 83.2 s | **~599 s** | ✅ excelente |
| **full VAE** 512²×4 | 490.3 s | **319.9 s** | **~844 s** | ✅ ≈ misma imagen |
| sdxs 256²×1 | 7.7 s | 2.4 s | **~13.5 s** | ✅ perfecto |
| sdxs 256²×2 | 12.6 s | 2.4 s | **~18.5 s** | ✅ |
| sdxs 256²×3 | 18.3 s | 2.4 s | **~24 s** | ❌ mush |
| sdxs 256²×4 | 23.8 s | 2.4 s | **~30 s** | ❌ mush |
| sdxs 512²×1 | 23.9 s | 71.9 s | **~99 s** | ✅ perfecto (coche azul) |
| sdxs 512²×2 | 48.6 s | 73.8 s | **~124 s** | ✅ (PSNR 37.5 dB vs ×1) |
| sdxs 512²×3 | 68.9 s | 72.0 s | **~144 s** | ❌ mush (8.5 dB vs ×1) |
| sdxs 512²×4 | 93.5 s | 71.8 s | **~169 s** | ❌ mush total (9.8 dB) |

*(Métricas: PSNR vs ×1 y nitidez = varianza del laplaciano, en
`models/tae_compare.py`. Imágenes: `models/tae_r*.png`, `sdxs_r*.png`,
`fullvae_r512_s4.png`.)*

### H33 — taesdxl es tan estable como el VAE completo y ×3.8 más rápido; NitroFusion tolera 1-4 steps

- **VAE completo vs taesdxl a 512²×4 steps: PSNR 26.2 dB, misma imagen**
  (misma semilla, solo cambia el decodificador). Nitidez: tae 693 vs full 640.
  → **taesdxl no pierde calidad perceptible** y el decode pasa de
  **320 s → 83 s (×3.8)**. Receta: taesdxl + `--conv-direct auto,vae=on`
  para todo (decode final 23 s, ver notas abajo).
- **NitroFusion (vibrant) compone en 1-4 steps a 512²** — la "deformación"
  de T6 (q4, 1 step) era solo el morro ligeramente torcido; con q8 sale
  bien en 1 y mejora con 3-4 steps (s4 es el más nítido y limpio). Su
  scheduler `sgm_uniform + shift 500` **sí tolera más steps** (a diferencia
  de SDXS, ver H34).
- Ambos tiny encoders (taesdxl y el de SDXS) pesan **exactamente 4.67 MB**.

### H34 — SDXS rompe en ≥3 steps aunque se respete el scheduler nativo (refina H22)

- 256² y 512²: **×1 y ×2 perfectos, ×3 y ×4 = mush total** (nitidez
  580→265 a 512²; PSNR vs ×1 cae de 37.5 dB a 8.5 dB). El punto de quiebre
  es **el step 3**, idéntico en ambas resoluciones.
- **Refina H22:** el scheduler nativo arregla el caso de 1 step (T6d), pero
  **no hace multi-paso viable**: los sigmas del destilado one-step no
  acumulan bien a partir de 3. SDXS = modelo de **1 (máx 2) steps**.
- El decodificador NO es el culpable de SDXS: usa el mismo tiny de 4.67 MB
  y produce imágenes nítidas cuando el latent es válido.

### Anomalía y notas — resuelta: el probe `auto` es inestable para el VAE

- **Decode TAE 512² con `auto` = 73-85 s hoy vs 44.08 s en T6.** Descartada
  térmica: corrida en frío (cores a 2.0 GHz) dio **73.20 s** igual.
- **Causa: el camino que elige el probe.** Forzando
  `--conv-direct auto,vae=on` el mismo decode baja a **22.60 s (×3.2)** en
  SDXS y **23.24 s (×3.6)** en vibrant+taesdxl (83 s → 23 s), con imagen
  idéntica (mismo seed, verificado). El probe auto mide formas pequeñas y
  elige `im2col` (`im2col 12.1 ms vs direct 20.6 ms`) — **el error de
  formas no representativas (H14) también afecta al tiny VAE**, y además
  el resultado varía entre corridas (T6 probablemente cayó en el camino
  rápido: 44 s). **Receta: `--conv-direct auto,vae=on` SIEMPRE** (o al
  menos hasta arreglar el probe).
- **Totales 512² con la receta corregida:**
  - SDXS ×1: 24.4 + 22.6 + ~5 = **~52 s** · SDXS ×2 = **~76 s** (imágenes válidas)
  - vibrant+tae ×1: 127 + 23 + 34 = **~184 s** · ×4 = **~539 s**
  - SDXS 512²×1 a ~52 s es **la vía más rápida a 512² de toda la sesión**.
- El flag no toca el sampling (127.2 s idéntico en vibrant) → es un
  ahorro puro de decode.

### Estimación revisada de rendimiento (respuesta a la pregunta)

**Palancas descartadas por medición:** FP16 ×1, INT8 ×1.
**Palanca viva: calidad de kernel** — techo teórico ×16 (114/7),
**realista ×3-5** si GEMM/conv alcanzan 25-50 GFLOP/s (un GEMM decente
típicamente logra 30-70% del pico de registro).

| Escenario | Ganancia UNet | 512² 1 paso | 512² 4 pasos | 1024² 1 paso |
|---|---|---|---|---|
| **Actual** | 1× | ~199 s (TAE) | ~10 min | no probado (~8-10 min estimados) |
| **A: solo pipeline/overhead** (×1.3-1.5) | ×1.4 | ~130 s | ~6.5 min | ~7-8 min |
| **B: + kernels buenos** (×3-5) | ×3.5 | **~65-70 s** | **~3 min** | **~4-5 min** (riesgo VAE: H2) |

Condiciones: CLIP en CPU (31.5→7.8 s, ya medido), TAE para el decode.
**Veredicto:** 512 es alcanzable y aceptable en ambos escenarios (1-2 min
1-paso en A, ~1 min en B); 1024 1-paso es "bajo pero alcanzable" (4-8 min)
con el VAE como riesgo principal (colapso ×15, H2) → usar TAE o VAE-CPU
tiling; 1024 multi-paso (≥4) sigue sin ser práctico. **El orden de
trabajo correcto:** (1) escribir un GEMM/conv con buena occupancy, (2) no
perder tiempo en FP16/INT8.

---

## 28. Verificación de la receta corregida (R1–R3b, H36) y guía de comandos

**Petición:** "copiar hallazgos a TASK_5 · analizar build vs nueva build ·
crear guía de comandos actualizados · actualizar documentos · respaldar".

### H36 — El probe `auto` del VAE depende de la RESOLUCIÓN (refina H35)

A/B limpios a 256² con SDXS (mismo prompt/seed, `generate_image`):

| Flag VAE 256² | decode | Veredicto |
|---|---|---|
| `auto` (probe → im2col) | **2.34 s** | ✅ el probe acierta a 256² |
| `vae=off` forzado | **2.52 s** | ✅ idéntico al auto |
| `vae=on` forzado | **5.81 s** | ❌ ×2.4 **peor** |

A 512² (controles de la matriz T12):

| Flag VAE 512² | decode | Veredicto |
|---|---|---|
| `auto` (probe → im2col) | 71.9–73.9 s | ❌ el probe se equivoca |
| `vae=on` forzado | **22.1–22.6 s** | ✅ ×3.2 mejor |

- **El probe mide formas pequeñas `{32,64},{16,128}`** — equivalentes al
  workload de 256² → **acierta a 256², falla a 512²** (donde las convs del
  VAE son 4× más grandes y `im2col` materializa un buffer enorme en UMA).
- **Receta final:** `--conv-direct diffusion=off,vae=off` a 256² ·
  `--conv-direct diffusion=off,vae=on` a 512². `diffusion=off` siempre
  (H20: direct = +40% en UNet; además protege de la varianza del probe).
- El flag no toca el sampling — ahorro puro de decode. **El encode del TAE
  (img2img) también se acelera:** 18.2 s con `vae=on` vs ~54 s estimados
  con `auto` (T1).

### Tabla de verificación R1–R3b (`generate_image`, misma receta)

| Corrida | Flags | cond | sampling | decode | **TOTAL** | Control | Ganancia |
|---|---|---|---|---|---|---|---|
| R1 SDXS 256²×1 | `diffusion=off,vae=off`, te=cpu | 2.27 | 8.47 | 2.52 | **13.27 s** | 13.21 (auto) | ≈empate (probe acierta 256²) |
| R2 SDXS 512²×1 | `diffusion=off,vae=on`, te=cpu | 1.91 | 25.09 | 22.13 | **49.15 s** | 99.03 (auto) | **×2.0** |
| R3 vibrant 512²×1 | +taesd, `vae=on`, te=cpu (params disk) | 23.81 | 130.88 | 22.46 | **177.60 s** | 232.71 (auto) | ×1.31 |
| **R3b** vibrant 512²×1 | + **`--params-backend te=cpu`** | **8.43** | 131.92 | 22.24 | **162.65 s** | 232.71 (auto) | **×1.43** |
| R4 img2img SDXS 512² | `vae=on`, te=cpu | 0.78 (+18.16 enc) | 25.11 | 21.52 | **65.94 s** | 155.43 (T1) | **×2.4** |
| R5 Turbo 512²×1 | `ays`, `vae=on`, te=cpu | 8.35 | 130.59 | 22.46 | **161.48 s** | 217.26 (T11) | **×1.35** |

- **Imágenes válidas** en todas (R1–R5); R3b idéntica a R3 (mismo tamaño de
  PNG — colocar pesos en RAM no cambia resultados).
- **`--params-backend te=cpu` (nuevo):** auto-fit decide `cpu` vs `disk` para
  los pesos del CLIP según la RAM libre; si sale `disk`, el cond sube
  8.4 → 23.8 s (lecturas durante el cálculo). Forzarlo = **−15.4 s** en
  vibrant/Turbo (835 MB extra en RAM, sin thrash medido).
- Nota R1: a 256² la receta empatan con `auto` (13.27 vs 13.21) — el probe
  ya elegía bien ahí; el valor de forzar es **determinismo** (H35: el probe
  varía entre corridas).

### Salida: `models/GUIA_COMANDOS.md`

Guía de comandos actualizada con los 6 casos (A SDXS 256² · B SDXS 512² ·
C vibrant+tae · D Turbo · E img2img · F LoRAs), alternativas por caso,
tabla de descartados (FP16/INT8, q4_0, karras, ≥3 steps SDXS, VAE full…)
y gotchas (SIGPIPE, térmica, probe).

---

## 14. Cierre de la fase 2

**Eliminados:** `models/nitrosd-vibrant_q4_0.gguf` (2.6 GB, decisión del usuario;
quedan sus PNG de resultado como evidencia).

**Scripts de la fase 2** (reproducibles): `models/ggml_round.sh`,
`models/ggml_round2.sh`, `models/threads_round.sh`, `models/loader_round.sh`.

**Plan de tareas dirigidas:** ver §15 y `models/TASK_5.md` (LoRAs = otra sesión).

**Pendientes:**
1. Fase 2 de conversión (H10) — ahora sin modelo Nitro q4_0, usar safetensors origen.
2. ~~`--conv-direct on` a 512² (H2/H14)~~ → **hecho (T2, H20)**: malo para UNet,
   bueno para VAE → T2b (mixto) y cierre pendiente.
3. Confirmar `DISABLE_ASYNC` con benchmark riguroso (n≥3 intercalado en frío).
4. Prompt corto vs largo en Turbo (sugerencia §13).
5. taesdxl en `docs/models/taesd.md` (§2).
6. Candidatos a issue upstream: buffer cache inactivo en UMA sin env var (H12),
   budget del probe FA hardcodeado (H13), formas del probe de conv (H14/H20).
7. Anomalía TAE 72 s vs 44 s en T1 (vigilar en T3).
