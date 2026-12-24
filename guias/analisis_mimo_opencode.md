# Análisis de la sesión — MiMo (OpenCode)

**Fecha:** 2026-12-21 · **Sesión:** evaluación SDXS/NitroFusion/Turbo en stable-diffusion.cpp
**Autor:** MiMo (agente OpenCode) · **Contrapunto:** análisis del usuario (pendiente)

> Análisis técnico-personal de la sesión. No es el informe factual
> (`sesion_clave.md`): aquí pongo mi lectura, lo que cambiaría y lo que me llevó.
> El análisis del usuario convivirá con este documento.

---

## 1. Lo que yo daría por hecho ahora (mi lista de verdades)

1. **CPU > GPU en este dispositivo, y no es marginal: ×2.6.** El hallazgo que
   cambia el mapa mental de la sesión. No es "la GPU no sirve" — es que el
   driver Vulkan de este Mali-G57 sirve peor que 8 cores ARM para difusión.
   Todo lo que asumí en la primera mitad de la sesión (VAE en GPU = normal,
   sampling en GPU = normal) quedó corregido por un solo test de 59 s.

2. **El thermal es una variable de experimentación de primer nivel.** 58.7 s →
   95.3 s por el mismo comando es un ×1.6. Casi todos los "resultados" de
   sesiones anteriores que comparaban runs no controlados son sospechosos.
   Esta sesión la arruinó dos veces (ronda `-t`, ronda GGML) y la arregló
   entenderla.

3. **`GGML_VK_DISABLE_ASYNC=1` es real, repetible y gratis.** Señal en dos
   modelos distintos (−19% decode 512², −8.8% y −2.2% total en Turbo 256²),
   sin coste de calidad. Es lo único accionable que salió del tuning.

4. **La calidad de imagen la decide el modelo/scheduler, no la cuantización.**
   Vibrant Q8 y Turbo Q8 empatan en tiempo y difieren en estilo: los
   "derretidos" de Turbo son `ays` a 1 paso, no el Q8. Aprendí a no culpar a
   la cuantización por defectos de composición.

5. **`sesion_clave.md` §2 vale más que cualquier benchmark**: la tabla de
   "qué modelo quedó, cuánto pesa y por qué" es lo que haré en dos semanas.

## 2. Lo que me salió mal (y por qué)

- **Ronda `-t` desperdiciada:** lancé 4 corridas contra un sistema ya
  caliente y comparé contra una baseline fría. El control (`control2`) vino
  después, cuando ya era tarde para rescatar la ronda. **Lección:** el
  control debe ir *primero* (y después), nunca después de la mitad.
- **Ronda GGML igual:** el "control" fue la primera corrida de 5 seguidas —
  sirvió dentro de la ronda pero no contra T6. Comparé 74 s vs 44 s como si
  fueran el mismo experimento cuando el régimen térmico era distinto.
- **Confirmé lo que el usuario ya intuía tarde:** él venía diciendo
  "degradación por memoria/térmico" desde `idea_experimental.txt` y yo
  prioricé descartar su hipótesis de llvmpipe (que era descartable en 10
  líneas de `readelf`) antes que medir el thermal, que era el factor real.
  El orden de investigación debería haber sido al revés: **primero lo que
  cambia los números, después lo que solo aclara conceptos.**
- **Descarté `GGML_VK_ENABLE_MEMORY_PRIORITY` y `REUSE_BUFFERS` por código
  sin verificar empíricamente** — acerté, pero fue razonamiento a priori.
  Barato aquí; peligroso como hábito.
- **Hipótesis del usuario sobre el prompt específico:** la registré como
  "no confirmada" y no la medí (1.5 min de corrida). Pendiente honesto: fue
  su idea, yo debí priorizarla por el coste.

## 3. Lo que mejoraría de mi propio proceso

1. **Control térmico como protocolo fijo:** antes de cada ronda, verificar
   `/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq` — si algún núcleo
   está < 2.0 GHz, esperar. Y correr baseline → corridas → baseline.
2. **Tests baratos primero:** CPU vs GPU (59 s) tenía que ser el test 0 de
   toda sesión, no el test de la segunda mitad. Habría reencuadrado todo.
3. **La duda del usuario como backlog con coste:** cada hipótesis suya
   (llvmpipe, loader genérico, prompt específico) la trato con coste/impacto:
   - llvmpipe: 10 min, impacto conceptual → hecho tarde pero hecho.
   - loader genérico: 30 min, impacto = empate → pero cerró la duda para
     siempre (valor: elimina una búsqueda futura entera).
   - prompt específico: 1.5 min, impacto potencial en el 50% del tiempo
     (conditioning) → **debía ir primero y no fue.**
4. **Comunicar incertidumbre con más frío:** en la ronda GGML llamé
   "señal" a −19% con n=1 y en Turbo a −8.8% con n=1. Es consistente entre
   rondas, pero sigo sin tener n≥3 intercalado. Lo dejé anotado, pero en la
   conversación sonó más definitivo de lo que los datos permiten.

## 4. Mis 3 candidatos a issue upstream (accionables, con evidencia)

| # | Issue | Evidencia | Impacto |
|---|---|---|---|
| 1 | **Buffer cache permanently off en iGPUs, sin override** | `ggml-vulkan.cpp:17547` exige `!device->uma`; la mayoría de GPUs móviles son UMA → pierden la optimización y no hay env var | Alto (móvil) |
| 2 | **Probe de FA con budget 1000 ms hardcodeado** | `backend_probe.h:14`, sin flag ni env var → en Mali siempre `auto → off` aunque FA funcione (12/12 PASS con flag) | Medio |
| 3 | **Probe de conv con formas que no representan 512²** | `conv_direct.cpp:71` prueba `{32,64}/{16,128}` → elige im2col; sospechoso del ×15 del VAE (H2) | Alto (potencialmente el mayor de la sesión) |

Si subiera solo uno, sería el **#3** — es el único que podría explicar el
colapso ×15 del VAE, que es el problema de tiempo más grande que queda.

## 5. La receta final que me llevo (este dispositivo)

```sh
# Calidad (ganadora de la sesión):
GGML_VK_DISABLE_ASYNC=1 sd-cli -m models/nitrosd-vibrant_q8_0.gguf \
  --taesd models/vae/taesdxl.safetensors -p "..." \
  --steps 1 --cfg-scale 1 --scheduler sgm_uniform --timestep-shift 500 \
  -W 256 -H 256 --seed 42 -o out.png        # → 99 s, imagen impecable

# Si el tiempo aprieta: --backend cpu (×2.6 a 256² con q4_0; sin confirmar con Q8)
# Siempre: medir en frío, NUNCA comparar runs de sesiones distintas sin control.
```

## 6. Lo que diría al usuario

Tu intuición de la sesión fue mejor que mi orden de trabajo: acertaste con el
thermal ("la memoria sube y la degradación puede ser por eso"), con la
estabilidad del async, con que el prompt importa, y tu duda del loader —aunque
terminó en empate— era legítima y quedó zanjada con evidencia. El error mío
fue tratar tus hipótesis como cosas a descartar en vez de como backlog con
coste. La próxima sesión empiezo por tus ideas más baratas.

Y sí: tu juicio de imagen fue el que cerró la sesión — Vibrant Q8 > Turbo Q8
en estilo, y las métricas solo lo confirmaron.
