# TASK_5 — Test de compute shaders: PBR + ray marching (+ medición CPU/RAM)

**Fecha planificada:** 2026-12-21 · **Estado:** ✅ completada (2026-12-23)
**Depende de:** Tarea 3 completada
**Contexto:** `docs/development/sesion_clave.md` §15/§18-§27 · `demos_compute/README.md`
(análisis `analisis_mimo_opencode.md` / `sesion_clave_analisis_usuario.md`)

---

## Objetivo

Dos cosas en una ronda, según indicaciones del usuario:

1. **Test de compute shaders PBR / ray marching** — evaluar cómo se comporta
   el Mali-G57 con shaders de cómputo pesados fuera del pipeline de difusión
   (el usuario quiere ver potencial de la GPU con trabajo "puro").
2. **Medición de CPU/RAM durante carga de steps** — con `htop` ya instalado
   (3.5.3, `/data/data/com.termux/files/usr/bin/htop`), capturar qué hace el
   celular mientras la CPU trabaja "constantemente" (sus palabras:
   "Mediatek parece usar con más frecuencia los hilos CPU, es como si
   estuvieran activados constantemente").

## 2a — Medición CPU/RAM con htop (durante Tarea 3 o ronda de steps)

### Comandos

```sh
# htop interactivo (en Termux):
htop
#   F5 = vista árbol, F6 = ordenar por %CPU, F9 = kill
#   captura no interactiva para el informe:
htop -d 10 -C > /sdcard/backup-vulkan/htop_capture.txt   # -C columnas estables, -d delay

# muestras periódicas sin htop (para log del informe):
while true; do
  date +%T
  top -bn1 | head -15
  cat /proc/meminfo | grep -E "MemTotal|MemFree|MemAvailable|SwapFree"
  cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | tr '\n' ' '; echo
  sleep 5
done > models/t3_monitor.log
```

### Métricas a capturar

| Métrica | Dónde | Por qué |
|---|---|---|
| %CPU por core | `htop` / `top -bn1` | ¿usa los 8 hilos o se desbalancea? (hipótesis usuario) |
| Memoria (RSS del proceso) | `htop` / `/proc/PID/status` | ¿el modelo Q8 4.1 GB se pagina a swap? |
| Swap used | `free -m` / `procps` | thrash ya visto: ×1.6 de degradación (H15) |
| Frecuencia por core | `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` | thermal/throttling (2 núcleos bajan a 1.09 GHz bajo carga) |
| Estado de threads | htop per-column `THR` | pool de ggml vs hilos del sistema |

### Desde el PC (ADB) — qué tiene el celular

```sh
adb shell getprop ro.product.model          # modelo exacto
adb shell getprop ro.board.platform         # SoC (MediaTek)
adb shell dumpsys cpuinfo | head -30        # quién usa la CPU AHORA
adb shell top -n 1 -o %CPU                  # procesos por %CPU
adb shell cat /proc/cpuinfo                 # cores/lítica
adb shell cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq
adb shell dumpsys meminfo com.termux | head # RAM de Termux
```
**Nota:** el SoC no lo hemos identificado aún (el usuario dice "MediaTek";
el usuario menciona "2 núcleos bajan a 1.09 GHz" = big.LITTLE probable).
Con `getprop ro.board.platform` queda confirmado.

## 2b — Test de compute shaders PBR / ray marching

### Opciones (por orden de viabilidad en Termux)

| Opción | Paquete/medio | Nota |
|---|---|---|
| **A. `vulkan-cube` / ejemplos_compute** | si existe en repo termux | ❓ verificar `apt search vulkan-cube` |
| **B. `vulkan-samples` (Khronos)** | no empaquetado en Termux | compilar = mucho trabajo |
| **C. Shader propio mínimo** | `glslangValidator` (paquete `shaderc`/`glslang`) + `vulkaninfo` | ✅ **viable**: compute shader de ray marching PBR simple, SPIR-V, dispatch con `vulkan-sample` no existe... |
| **D. Demo existente en C++** | `raymarching` + ncnn/vulkan | ncnn ya instalado (`realesrgan-ncnn-vulkan`) — su runtime Vulkan funciona |
| **E. `termux-x11` + glmark2/es2 demo** | GL → ANGLE → Vulkan | mide raster, no compute puro |

**Plan tentativo C (recomendado):**
1. Escribir GLSL compute shader: esfera PBR (metal-rough), iluminación
   punctual, **ray marching** con SDF + sombras (soft shadow march) + AO.
2. Compilar con `glslangValidator -V` → SPIR-V.
3. Programa C mínimo (~200 líneas) con volcado a PNG (o raw → convert con
   ImageMagick `convert`).
4. Medir: tiempo de dispatch para 512×512 y 1024×1024, iteraciones de ray
   (64/128/256), con y sin `GGML_VK_DISABLE_ASYNC=1`.

**Qué buscamos:**
- ¿El driver Mali tienta en compute puro (ray marching es ALU-bound)?
  → si acelera bien vs CPU, confirma H11: el problema de la difusión son
  los **kernels** (conv im2col), no la GPU.
- Comparar con CPU: mismo SDF en C++ single-thread y 8 threads.

### Criterios de éxito
- [ ] Shader compila y corre en Mali-G57 (sin validation errors)
- [ ] Tiempo GPU vs CPU medido (mismas iteraciones)
- [ ] Frecuencias CPU/GPU durante el dispatch (¿throttling?)
- [ ] Conclusión escrita en `sesion_clave.md` §15 (o nueva sección)

## Orden acordado

```
T1 img2img anime SDXS ✅ → T2 parque noche conv-direct ✅ → T2b mixto ✅
→ T3 pasarela 4 steps + htop/adb ✅ → T4 LoRAs ✅ (otra ronda) → TASK_5 ✅
→ T12 matriz TAE ✅ → receta corregida (H35) ✅
```

## Resultados

### 2a — Medición CPU/RAM (hecha en T3, `sesion_clave.md` §15)

| Métrica | Resultado |
|---|---|
| %CPU global durante sampling | `800%idle`, **0%user** — sd-cli usa 0–4% CPU |
| %CPU de sd-cli | solo en cargas de tensor: 60–176% (breves) |
| RES de sd-cli | 13M → 238M → **4.0G (53.1% RAM)** |
| Swap | sin thrash en Vulkan (el ×1.6 de H15 fue en `--backend cpu`) |
| Frecuencias | cores 0–5 **fijos a 2.0 GHz**; cores 6–7 oscilan **919 MHz–2.05 GHz** |

**Conclusión a la pregunta del usuario** ("los hilos CPU parecen activados
constantemente"): **no lo están** — en Vulkan la CPU está idle al 100% y la
GPU hace todo el trabajo. La percepción de CPU constante corresponde al modo
`--backend cpu`, no a Vulkan.

### 2b — Suite de compute shaders (Tests 00-09, `demos_compute/`)

Ejecutada como opción C del plan (shader propio mínimo: GLSL → `glslc` →
SPIR-V → programa C con timestamps Vulkan). Resultado completo en
`demos_compute/README.md` y `sesion_clave.md` §18-§25.

| Test | Workload | GPU vs CPU | Hallazgo |
|---|---|---|---|
| 00 | vulkaninfo | — | subgroups 32, FP16/INT8, buffer_device_address, descriptor indexing, timeline semaphores, transform feedback sin usar; `timestampPeriod=76.92 ns` |
| 01 | matmul tiled | **×1 (empata)** | 5.7-7.3 GFLOP/s ≈ 1 hilo CPU → **H25** |
| 01b | pico ALU + FP16 real | pico **114 GFLOP/s**; FP16 = **×1.00** | FP16/INT8 descartados; kernels reales = **6% del pico** → **H32** |
| 02 | PBR raster vs fake | **×39-144 a favor GPU** | hardware de raster dedicado → **H26** |
| 03 | ray marching SDF | **×15-22 a favor GPU** | ALU SIMT puro sin shared-mem ni barriers → **H27** |
| 04 | conv 3×3 im2col vs direct | im2col+GEMM gana **×1.56** al mejor direct | el ×3.7 de ggml es overhead del pipeline im2col → **H28** |
| 05 | GPU instancing | 1 draw ×N = **0.16 µs/obj** vs 1.7 µs | ×10 barato; indirectos NO ayudan (`multiDrawIndirect=0`) → **H29** |
| 06 | frame generation | lerp **1.2-1.9 ms fijo** | calidad limitada **sin motion vectors** → **H30** |
| 09 | state changes | ≤**+23% GPU** | manda el nº de draws → **H31** |

FSR 1 / FSR 2.1 (Tests 07-08) **descartados por decisión del usuario**.

**Veredicto sobre H11: CONFIRMADO** — la frase que resume la suite:

> **La GPU Mali no es débil: es débil exactamente en el tipo de compute que
> le pone la difusión (tiling + shared memory + barriers).**

Raster ×39-114 → ALU puro ×15-22 → matmul tiled ×1 → difusión conv ×0.4.
Degradación monótona al subir shared memory y sincronías.

### H32 — FP16 y INT8 NO son palancas (Test 01b)

- Pico ALU: **114.15 GFLOP/s (f32)** vs **114.03 (f16)** = **×1.00** — el
  hardware no gana nada con precisión reducida (sin `VK_KHR_shader_integer_dot_product`).
- matmul f16 **×0.8** (peor: conversiones de conversión).
- **Kernels reales al 6% del pico** (6.4-7.3 de 114) → el techo es
  **calidad de kernel** (GEMM/conv con occupancy), no precisión.
- Estimación: 512² 1-paso = ~130 s (solo pipeline) / ~65-70 s (kernels
  buenos ×3.5); 1024² 1-paso = 4-8 min (riesgo VAE: H2).

### H33 — taesdxl es tan estable como el VAE completo y ×3.8 más rápido (T12)

- VAE completo vs taesdxl a 512²×4 steps: **PSNR 26.2 dB, misma imagen**
  (misma semilla); decode **320 s → 83 s (×3.8)**.
- NitroFusion (vibrant) **compone en 1-4 steps** a 512² con
  `sgm_uniform + shift 500`; su scheduler sí tolera más steps.
- Receta: **taesdxl + `--conv-direct auto,vae=on` para todo**.
- Ambos tiny encoders (taesdxl y el de SDXS) pesan exactamente **4.67 MB**.

### H34 — SDXS rompe en ≥3 steps (refina H22)

- 256² y 512²: **×1 y ×2 perfectos, ×3 y ×4 = mush total** (PSNR vs ×1:
  37.5 dB → 8.5 dB). Punto de quiebre = **el step 3**, igual en ambas resoluciones.
- Scheduler nativo arregla 1 step (T6d) pero **no hace multi-paso viable**.
- **SDXS = modelo de 1 (máx 2) steps.** El decodificador NO es el culpable.

### H35 — El probe `auto` del VAE es inestable → receta corregida

- Decode TAE 512² con `auto` = **73-85 s** (y varía entre corridas: T6 cayó
  en 44 s). Descartada térmica (corrida en frío: 73.20 s).
- Causa: el probe mide formas pequeñas (`im2col 12.1 ms vs direct 20.6 ms`)
  y elige mal para 512² (H14 también afecta al tiny VAE).
- **Forzando `--conv-direct auto,vae=on`: 22.60 s en SDXS (×3.2) y 23.24 s
  en vibrant+taesdxl (×3.6)**, imagen idéntica (mismo seed, verificada).
- **Receta: `--conv-direct auto,vae=on` SIEMPRE** (o al menos hasta arreglar
  el probe). No toca el sampling — ahorro puro de decode.

### Récords 512² con la receta corregida

| Caso | Total 512² |
|---|---|
| SDXS ×1 step | **~52 s** (la vía más rápida de toda la sesión) |
| SDXS ×2 steps | **~76 s** |
| vibrant+taesdxl ×1 | **~184 s** |
| vibrant+taesdxl ×4 | **~539 s** |

### Recursos de esta tarea

- Suite: `demos_compute/` (8 tests + Test 01b FP16/ALU, `README.md` con gotchas).
- Scripts: `models/tae_matrix.sh` (18 corridas), `models/tae_compare.py` (PSNR+nitidez).
- Hallazgos completos: `docs/development/sesion_clave.md` §15, §18-§27.
- Guía de comandos actualizada: `models/GUIA_COMANDOS.md`.
