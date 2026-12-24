# sdcpp-termux-vulkan

Guías, suite de compute shaders y parches para correr **stable-diffusion.cpp**
con backend **Vulkan** en **Termux/Android (ARM)** — evaluados sobre un
**Infinix Note 12** con GPU **Mali-G57 MC2** (Vulkan 1.1.177, driver
propietario v1.r32p1, UMA 7.5 GiB, 8 núcleos @ 2.0 GHz).

Este repo **no** contiene el código de stable-diffusion.cpp ni binarios: solo
los documentos, scripts y parches generados durante la sesión de evaluación
(2026-12). El árbol base es upstream `532d2c1` + los diffs de `parches/`.

## Empieza aquí

| Archivo | Qué contiene |
|---|---|
| [`guias/GUIA_COMANDOS.md`](guias/GUIA_COMANDOS.md) | ⭐ **Recetas verificadas** para generar imágenes: SDXS/NitroFusion/SDXL-Turbo, img2img, LoRAs, flags por resolución (`conv-direct`, `te=cpu`), tiempos medidos (13 s–163 s) y tabla de descartados |
| [`guias/sesion_clave.md`](guias/sesion_clave.md) | Informe completo §1–§28: porte Vulkan 1.1, CPU vs GPU, hallazgos H1–H36, suite compute, tiempos |
| [`guias/INFORME-vulkan-1.1.md`](guias/INFORME-vulkan-1.1.md) | Build/porte de Vulkan 1.1 para Android API 24+ (NDK Termux) |
| [`guias/TASK_5.md`](guias/TASK_5.md) | Estado y resultados de la tarea de compute shaders |
| [`guias/analisis_mimo_opencode.md`](guias/analisis_mimo_opencode.md) | Análisis de la sesión |
| [`demos_compute/`](demos_compute/) | Suite de benchmarks Vulkan (compute + graphics): ALU pico, GEMM/conv, probe conv-direct, framegen, PBR, raymarch — fuentes y `build.sh` |
| [`parches/`](parches/) | `patch-top.diff` (repo principal) y `patch-ggml.diff` (submodule ggml): Vulkan 1.1 + fix Android queue |
| [`scripts/`](scripts/) | `tae_matrix.sh` / `tae_compare.py`: matriz de comparación TAE vs VAE completo (PSNR, nitidez) |
| [`binarios/`](binarios/) | `sd-cli.zip` y `sd-server.zip` (build Vulkan 1.1, `532d2c1` + parches; comprimidos con `zip -9`) |
| [`imagenes/`](imagenes/) | ~97 imágenes de resultados de la sesión (TAE vs VAE, LoRAs, recetas R1-R5, matriz T12) |

## Resumen de hallazgos clave

- **Receta base:** `--backend te=cpu --params-backend te=cpu --conv-direct diffusion=off,vae=on|off`
  — CLIP en RAM (cond −3.8×), VAE directo según resolución (decode ×3.2 a 512²).
  El probe `auto` del VAE **falla a 512²** (H35/H36): forzar el flag.
- **FP16/INT8 no sirven** en este driver (H32): pico ALU idéntico f32/f16
  (×1.00), ext `integer_dot_product` ausente. El techo es la **calidad de
  kernel** (GEMM/conv al 6% del pico: 114 → 7 GFLOP/s).
- **CPU le gana a la GPU** en sampling a 256² (H11), pero con la receta la
  ruta Vulkan gana a 512²: SDXS 1-step = **49 s**, vibrant+tae = **163 s**.
- Límites por modelo: SDXS 1–2 steps (≥3 = mush, H34), NitroFusion 1–4 steps
  (`sgm_uniform --timestep-shift 500 --cfg-scale 1`), Turbo 1 step (`ays`).

## Galería destacada — Infinix Note 12 · Mali-G57 MC2

Las dos imágenes de **NitroFusion** con mejor estilo visual de la sesión
(prompt T3, seed 42, 512², cfg 1):

### 🎨 `fullvae_r512_s4.png` — el mejor estilo visual (VAE completo)

![NitroFusion vibrant q8, 512², 4 steps, VAE completo](imagenes/fullvae_r512_s4.png)

- **NitroFusion vibrant q8 · 512² × 4 steps · VAE completo · seed 42**
- Tiempo total **842.92 s**: cond 32.67 + sampling **490.27** + decode VAE
  **319.90 s** — la imagen más nítida y limpia de toda la matriz T12.
- Con la receta actual (taesdxl + `vae=on` + `te=cpu`) el mismo shot baja a
  **~512 s** (decode 320 → 22 s, cond 33 → 8 s).

### ⚡ `nitro_vibrant_512_tae.png` — estilo vibrante en 1 paso

![NitroFusion vibrant q4, 512², 1 step, TAE](imagenes/nitro_vibrant_512_tae.png)

- **NitroFusion vibrant q4 · 512² × 1 step · TAE · sgm_uniform shift 500**
- El morro algo torcido (q4, 1 paso) no le resta estilo — con **q8 + 3-4
  steps** (misma familia) sale perfecto: ver el de arriba.

### 🏎️ Contraste de velocidad: SDXS 512² (el más rápido a resolución completa)

| Caso | Steps | **TOTAL** | Nota |
|---|---|---|---|
| **SDXS 512² (receta R2)** | 1 | **49.15 s** | mejor relación calidad/velocidad a 512² |
| SDXS 512² (receta R2) | 2 | ~76 s | válido; ≥3 = mush (H34) |
| NitroFusion + tae 512² | 1 | 162.65 s | más estilo, ×3.3 más lento |
| NitroFusion + tae 512² | 4 | ~512 s | **máxima calidad visual** |

> **Próximos pasos:** optimizar el pipeline y presentar nuevas imágenes con
> LoRAs — especialmente **`gta_ish_sdxl`** (el combo GTA va a ser especial).

## Uso rápido (guías)

Ver [`guias/GUIA_COMANDOS.md`](guias/GUIA_COMANDOS.md) — contiene los comandos
completos listos para copiar con sus tiempos medidos y alternativas por caso.

## Build

1. Clonar stable-diffusion.cpp (upstream `532d2c1` o posterior).
2. Aplicar `parches/patch-top.diff` y `parches/patch-ggml.diff`
   (porte Vulkan 1.1 + fix del queue de Android en ggml).
3. Compilar con NDK Termux (clang, aarch64, API 24+), detalles en
   `guias/INFORME-vulkan-1.1.md`.

**Binarios ya compilados:** `binarios/sd-cli.zip` y `binarios/sd-server.zip`
— descomprimir en el directorio de trabajo del árbol compilado
(`unzip binarios/sd-cli.zip -d build-vulkan/bin/`).

## Dispositivo de medición

**Infinix Note 12** · Mali-G57 MC2 · Vulkan 1.1.177 v1.r32p1 · Mesa userspace · UMA 7.53 GiB ·
8× Cortex-A76 @ 2.0 GHz · `multiDrawIndirect=0` · subgroups 32 ·
`shaderFloat16=true` (pero sin ganancia medida) · ext
`VK_KHR_shader_integer_dot_product` **ausente**.
