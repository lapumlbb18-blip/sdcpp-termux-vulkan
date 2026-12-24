# GUIA_COMANDOS — Recetas verificadas para generar imágenes (Mali-G57 / Termux)

**Fecha:** 2026-12-23 · **Build:** `build-vulkan` (HEAD `532d2c1` + parches Android)
**Verificación:** corridas R1–R5 con la receta corregida (H35/H36, `sesion_clave.md` §28)
**Estado de los tiempos:** `generate_image` (pipeline, sin carga de modelo); ±10% según térmica.
"Control" = misma corrida con `auto` + te en GPU (sin receta corregida).

---

## 0. Base común

```sh
cd /data/data/com.termux/files/home/stable-diffusion.cpp
BIN=./build-vulkan/bin/sd-cli
```

| Recurso | Ruta |
|---|---|
| SDXS (0.64 GB, 256²–512², 1–2 steps) | `models/sdxs-512-tinySDdistilled_Q8_0.gguf` |
| NitroFusion vibrant Q8 (4.1 GB, ≥512², 1–4 steps) | `models/nitrosd-vibrant_q8_0.gguf` |
| SDXL-Turbo Q8 (≥512², 1 step) | `models/sdxl-turbo/sd_xl_turbo_1.0.q8_0.gguf` |
| TAE decoder (9.8 MB, para vibrant/turbo) | `models/vae/taesdxl.safetensors` |
| LoRAs | `models/loras/` (+ `--lora-model-dir models/loras`) |

**Reglas de ejecución:**

1. **Enfriamiento:** antes de corridas largas, ≥1.9 GHz en todos los cores:
   `cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`
2. **Log a archivo, sin `| head`** — `head` mata el proceso por SIGPIPE antes
   de muestrear (bug observado, §16).
3. `--mmap` siempre. `--seed` fijo para reproducción.
4. No correr corridas en paralelo (MemAvailable llega a 45 MB, H15: thrash ×1.6).

---

## 1. Receta base — los 3 flags que importan

```sh
--backend te=cpu --params-backend te=cpu             # CLIP+pesos en CPU/RAM, difusión+VAE en GPU
--conv-direct diffusion=off,vae=<on|off>             # VAE según resolución (§1.2 abajo)
--taesd models/vae/taesdxl.safetensors               # SOLO vibrant/turbo (SDXS trae el suyo)
```

### 1.1 `--backend te=cpu --params-backend te=cpu` ✅ verificado (R1–R5)

El auto-fit expande `te=cpu` a `te=cpu,diffusion=Vulkan0,vae=Vulkan0` (la
difusión **no** se va a CPU — comprobar en el log: `auto-fit: --backend "te=cpu,..."`).
**Forzar también `--params-backend te=cpu`** para que los pesos del CLIP vivan
en RAM: si auto-fit los deja en `disk` (depende de la RAM libre), el cond
se dispara (23.8 s vs 8.4 s). Cuesta +835 MB de RAM — medido sin thrash.

| Modelo | cond. te=Gpu | params `disk` | **params `cpu` (RAM)** |
|---|---|---|---|
| SDXS (158 MB) | 3.0–3.3 s | 1.9–2.3 s (auto-fit ya elige cpu) | **1.9–2.3 s** |
| Vibrant (835 MB) | 31.9 s | 23.81 s | **8.43 s** (R3b) |
| Turbo (835 MB) | 31.7 s | — | **8.35 s** (R5, auto-fit eligió cpu) |

### 1.2 `--conv-direct` por resolución — H35/H36 (NUEVO, matica H35)

El probe `auto` mide formas pequeñas → **acierta a 256² y se equivoca a 512²**:

| Resolución | Flag correcto | decode medido | Mal camino |
|---|---|---|---|
| **256²** | `--conv-direct diffusion=off,vae=off` | **2.3–2.5 s** | `vae=on` = 5.8 s (×2.4 peor) |
| **512²** | `--conv-direct diffusion=off,vae=on` | **22.1–22.6 s** | `auto` = 71.9–73.9 s (×3.2 peor) |

- `diffusion=off` siempre: el UNet con direct cuesta **+40%** (H20) y además
  protege contra la varianza del probe (si el probe cambia a `on`, la difusión
  se pone peor).
- **Prohibido `--conv-direct on` global** (H20). Los flags legacy
  `--vae-conv-direct`/`--diffusion-conv-direct` están deprecados.
- El flag **no toca el sampling** — es ahorro puro de decode.

### 1.3 TAE vs VAE completo — H33

taesdxl = calidad del VAE completo (**PSNR 26.2 dB, misma imagen**) ×3.8 más
rápido → **taesdxl para todo** (vibrant/turbo). SDXS ya trae su tiny (4.67 MB,
idéntico al de taesdxl).

---

## 2. Casos

### A. SDXS 256² — la vía más rápida (~14 s)

```sh
$BIN -m models/sdxs-512-tinySDdistilled_Q8_0.gguf --mmap \
  -p "TU PROMPT" -n "blurry, low quality, deformed, text, watermark" \
  --steps 1 --cfg-scale 1 --sampling-method dpm++2m \
  --conv-direct diffusion=off,vae=off --backend te=cpu \
  -W 256 -H 256 --seed 42 -o salida.png > salida.log 2>&1
```

| Fase | R1 (medido) |
|---|---|
| cond. | 2.27 s |
| sampling (1 step) | 8.47 s |
| decode (tiny VAE) | 2.52 s |
| **TOTAL pipeline** | **13.27 s** (+1–2 s carga de modelo) |

**Alternativas del caso:**

- **×2 steps** (`--steps 2`): ~19 s, imagen válida ✅ (máximo permitido).
- **LoRA:** añadir `--lora-model-dir models/loras` + `<lora:nombre:1.0>` en el
  prompt → +0.5–1.5 s (§2.4).
- Scheduler: **no tocar** — `dpm++2m` con scheduler *nativo* (default) es la
  receta T6d. `karras` rompe el modelo (H22).

### B. SDXS 512² — rápido a resolución completa (~52 s)

```sh
$BIN -m models/sdxs-512-tinySDdistilled_Q8_0.gguf --mmap \
  -p "TU PROMPT" -n "..." \
  --steps 1 --cfg-scale 1 --sampling-method dpm++2m \
  --conv-direct diffusion=off,vae=on --backend te=cpu \
  -W 512 -H 512 --seed 42 -o salida.png > salida.log 2>&1
```

| Fase | R2 (medido) |
|---|---|
| cond. | 1.91 s |
| sampling (1 step) | 25.09 s |
| decode (tiny VAE, `vae=on`) | 22.13 s |
| **TOTAL pipeline** | **49.15 s** (control `auto` = 99.03 s → **×2.0**) |

- **×2 steps** (`--steps 2`): **~76 s** ✅ válido. **×3+ = mush** (H34 — prohibido).
- Es la vía más rápida de toda la sesión a 512².

### C. Vibrant Q8 + taesdxl 512² (1–4 steps) (~184 s / ~535 s)

```sh
$BIN -m models/nitrosd-vibrant_q8_0.gguf --mmap \
  --taesd models/vae/taesdxl.safetensors \
  -p "TU PROMPT" -n "..." \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform --timestep-shift 500 \
  --conv-direct diffusion=off,vae=on --backend te=cpu --params-backend te=cpu \
  -W 512 -H 512 --seed 42 -o salida.png > salida.log 2>&1
```

| Fase | ×1 (R3b medido) | ×4 (estimado con receta) |
|---|---|---|
| cond. (CLIP en RAM) | **8.43 s** | 8.4 s |
| sampling | 131.92 s | ~482 s (125 s/step lineal) |
| decode (TAE, `vae=on`) | 22.24 s | ~22.5 s |
| **TOTAL pipeline** | **162.65 s** (control `auto` = 232.71 s → **×1.43**) | **~520 s** |

**Alternativas del caso:**

- **×2–3 steps:** escalan lineal (125 s/step); ×3 = mejor nitidez que ×1 (H33).
- **256²** (`-W 256 -H 256`, ~78 s ×1): funciona (matriz T12 ✅), pero la
  familia SDXL **colapsa a 256² con prompts complejos o con LoRA** (H24) →
  usar solo para bocetos rápidos.
- **`GGML_VK_DISABLE_ASYNC=1`:** señal histórica −7.5% total (H12: 233→216 s;
  H17 en Turbo: −8.8%) **pero pendiente de confirmación rigurosa** (n≥3
  intercalado en frío) — no incluido en la receta base.
- **Turbo como alternativa de estilo:** ver caso D.

### D. SDXL-Turbo Q8 512² 1 step (161 s — R5 ✅ verificado)

```sh
$BIN -m models/sdxl-turbo/sd_xl_turbo_1.0.q8_0.gguf --mmap \
  --taesd models/vae/taesdxl.safetensors \
  -p "TU PROMPT" -n "..." \
  --steps 1 --cfg-scale 1 --scheduler ays \
  --conv-direct diffusion=off,vae=on --backend te=cpu \
  -W 512 -H 512 --seed 42 -o salida.png > salida.log 2>&1
```

| Fase | R5 (receta) | T11 (control) |
|---|---|---|
| cond. | **8.35 s** | 31.72 s (×3.8) |
| sampling | 130.59 s | 135.55 s |
| decode (TAE, `vae=on`) | **22.46 s** | 49.55 s (×2.2) |
| **TOTAL pipeline** | **161.48 s** | **217.26 s** (→ **×1.35**) |

- Nota: el cond de Turbo salió **8.35 s** porque auto-fit colocó los pesos del
  CLIP en RAM (`params cpu`); si sale `params disk` (como en vibrant R3:
  23.81 s) se puede forzar con `--params-backend te=cpu` (ver §3).
- Estilo: zonas "derretidas" en detalles finos a 1 step (H18) — si importa,
  usar vibrant (mejor nitidez, +16 s).

### E. img2img (SDXS 512²) — 66 s (R4 ✅ verificado)

```sh
$BIN -m models/sdxs-512-tinySDdistilled_Q8_0.gguf --mmap \
  -i imagen_entrada.png \
  -p "TU PROMPT" --strength 0.6 \
  --steps 1 --cfg-scale 1 --sampling-method dpm++2m \
  --conv-direct diffusion=off,vae=on --backend te=cpu \
  -W 512 -H 512 --seed 42 -o salida.png > salida.log 2>&1
```

| Fase | R4 (receta) | T1 (control) |
|---|---|---|
| cond. | 0.78 s | 3.40 s |
| encode TAE (init) | **18.16 s** | ~54 s (estimado: el probe también frenaba el *encode*) |
| sampling | 25.11 s | 24.60 s |
| decode (TAE, `vae=on`) | **21.52 s** | 72.06 s (×3.3) |
| **TOTAL pipeline** | **65.94 s** | **155.43 s** (→ **×2.4**) |

- `--strength 0.6` recompone bastante (puede cambiar el sujeto); para
  **preservar la composición usar `--strength 0.4`**.
- El TAE codifica también la imagen de entrada — con `vae=on` el encode
  también se acelera (18 s vs ~54 s).

### F. LoRAs (cualquier caso)

```sh
# añadir a cualquier receta:
--lora-model-dir models/loras
# y en el prompt, al final:
"..., <lora:add_detail_xl:1.5>"
```

| LoRA | Modelo | Estado / nota |
|---|---|---|
| `add_detail_xl` 1.0–1.5 | SDXS / cualquiera | ✅ receta anti-borrosa (+7% sampling) |
| `gta_ish_sdxl` 1.0 | SDXS | ✅ estilo transferido (12 tensors K/V CLIP-L saltados, H23) |
| `street_art_sdxl` 1.0 | Vibrant | ✅ **solo ≥512²** (H24: a 256² colapsa) |
| `black_metal_art_sdxl` 0.7 | Turbo | ✅ trigger `black-metal-art` a w 0.7 |

**Coste:** +0.4–1.4 s de carga one-shot + 0–8% en sampling. Los 4 validados.

---

## 3. Alternativas transversales

| Alternativa | Efecto medido | Estado |
|---|---|---|
| `--backend te=cpu` | cond −1 s (SDXS) / −8 s (vibrant) | ✅ **en la receta** |
| `--conv-direct vae=on/off` por res. | decode ×3.2 (512²) / evita ×2.4 (256²) | ✅ **en la receta** |
| `--taesd taesdxl` | decode ×3.8, misma calidad (PSNR 26.2 dB) | ✅ **en la receta** |
| `GGML_VK_DISABLE_ASYNC=1` | −7.5% total (H12/H17) | ⏳ señal positiva, pendiente n≥3 |
| `--flash-attn on` | FA funciona (12/12 PASS) pero el probe lo apaga (H13) | ⏳ probar si aporta en atención |
| `--backend vae=cpu --vae-tiling --vae-tile-size 256` | VAE full 1220→362 s; +43 s/tile | solo si hace falta el VAE completo a 1024² (H2) |
| `--backend cpu` completo | 256² q4 = 58.7 s total (§10); probablemente aún competitivo a 256² con q8 | ⏳ no verificado con q8; a 512² estimado ~250 s > 163 s GPU → no |
| `--params-backend te=cpu` | cond vibrant **23.81 → 8.43 s** (R3b ✅), Turbo 8.35 s (R5 ✅) | ✅ **en la receta** (+835 MB RAM, sin thrash medido) |

## 4. Descartados (no usar, con su hipótesis)

| Flag / opción | Por qué no |
|---|---|
| FP16 / INT8 (`-float16` etc.) | **H32:** pico ALU idéntico f32/f16 (×1.00); ext `integer_dot_product` ausente; kernels f16 ×0.8 |
| Modelo q4_0 | ~4× más lento por FLOP en este GPU (sin int-dot); además ya eliminado |
| `--scheduler karras` con SDXS | **H22:** produce plano marrón/garbage |
| `--steps ≥3` con SDXS | **H34:** mush total a partir del step 3 (256² y 512²) |
| `--conv-direct on` (global) | **H20:** +40% en el UNet |
| 256² con familia SDXL + LoRA | **H24:** composición colapsa (control sin LoRA también colapsa) |
| VAE completo a 512² | 320 s vs 22 s (taesdxl+direct), misma imagen (H33) |
| Correr con `| head` en el pipe | SIGPIPE mata sd-cli antes de muestrear |
| `--backend cpu` completo a 512² | ~250 s estimados vs 184 s GPU+receta |

---

## 5. Tiempos actualizados (resumen — `generate_image`, R1–R5 ✅)

| Caso | Steps | cond | sampling | decode | **TOTAL** | Control (sin receta) |
|---|---|---|---|---|---|---|
| **A** SDXS 256² | 1 | 2.3 | 8.5 | 2.5 | **13.27 s** ⭐ | 13.21 s (auto) |
| A SDXS 256² | 2 | 2.3 | 12.6 | 2.5 | **~19 s** | — |
| **B** SDXS 512² | 1 | 1.9 | 25.1 | 22.1 | **49.15 s** ⭐ | 99.03 s (auto) → ×2.0 |
| B SDXS 512² | 2 | 1.9 | 48.6 | 22.1 | **~76 s** | — |
| **C** vibrant+tae 512² | 1 | 8.4 | 131.9 | 22.2 | **162.65 s** | 232.71 s (auto) → ×1.43 |
| C vibrant+tae 512² | 4 | 8.4 | ~482 | 22.2 | **~520 s** | ~844 s (full VAE) |
| **D** Turbo+tae 512² | 1 | 8.4 | 130.6 | 22.5 | **161.48 s** ✅ | 217.26 s (T11) → ×1.35 |
| **E** img2img SDXS 512² | 1 | 0.8+18.2 enc | 25.1 | 21.5 | **65.94 s** ✅ | 155.43 s (T1) → ×2.4 |

*±10% según térmica. Añadir 1–7 s de carga de modelo al arrancar.*

---

## 6. Gotchas

1. **El probe `auto` varía entre corridas** — por eso la receta *fuerza*
   `vae=on/off` en vez de confiar en `auto` (H35).
2. **Enfriamiento** entre corridas: sin él, sampling +5–8% (T10: cores a 1.17 GHz).
3. **SIGPIPE:** log siempre a archivo completo.
4. `DISPLAY=:0` (termux-x11) puede morir overnight — irrelevante para sd-cli CLI.
5. Monitor opcional: `htop` instalado (§2a TASK_5) — durante sampling la CPU
   está idle (0% user, H21); si ves CPU al 100%, estás en `--backend cpu`.

---

**Fuentes:** `docs/development/sesion_clave.md` §10–§28 (H11–H36) ·
`models/TASK_5.md` · `demos_compute/README.md` (H25–H32) ·
logs `models/rec_r*.log`, `models/verify_*.log`
