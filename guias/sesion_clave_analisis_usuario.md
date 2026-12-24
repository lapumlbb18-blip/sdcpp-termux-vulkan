# Análisis de la sesión — usuario

**Fecha:** 2026-12-21 · **Sesión:** evaluación SDXS/NitroFusion/Turbo en stable-diffusion.cpp
**Autor:** usuario del dispositivo (Mali-G57/Termux) · **Contrapunto:** `analisis_mimo_opencode.md`

> Análisis del usuario de la sesión, recopilado de su cierre de sesión.
> Convive con el análisis del agente: los dos juntos son el "análisis de la
> sesión" que se acordó.

---

## 1. Balance de hipótesis: algunas aciertan, otras no

- **Aciertos:** el Vulkan del fabricante y la CPU muy activa hacen un buen
  trabajo **aun con las dificultades medidas** — la CPU sobre todo (×2.6).
- **Acierto de juicio de imagen:** la degradación/derretimiento es en gran
  parte **por nuestra terquedad de ir solo a 256² y 1 step**: las imágenes de
  calidad real salen a **cfg 7, steps 20-30** y con el resto de sampling.
  La sesión exploró el extremo velocidad, no el extremo calidad.
- **No fue error de las imágenes generadas:** en parte acertamos en algunas
  (era una sesión distinta de la de las imágenes previas).
- Las sugerencias del usuario no todas acertaron (p. ej. la mejora del loader
  genérico terminó en empate), pero cerraron búsquedas para siempre.

## 2. Observaciones clave

1. **El VAE (codificador) es la clave de esta build** — confirmado por los
   números (1220 s a 512² = 81% del total; TAE 44 s).
2. **El problema del 512² es de Vulkan, no tanto de CPU** — el CPU escala
   lineal; el colapso ×15 es de la ruta GPU → posible optimización en una
   nueva build. Revisar la versión actual de stable-diffusion.cpp.
3. **Punto dulce:** encontrar el equilibrio entre lo que cargan UNet/DiT y
   las recetas de sd-cli para mejorar la velocidad de 512².
4. **Límite de peso del modelo:** RAM+GPU podrían cargar algo más pesado que
   4 GB o DiT de hasta 5 GB; quizás mejor un **f16 con características del
   SDXS 512**. El usuario estima el techo en **5–6 GB todo-en-uno**: los
   steps y las dimensiones nos atan hoy a ~4 GB, pero las generaciones
   rápidas/refresh recientes le hacen pensar que sí se llegaría a 5–6 GB.
5. **No habrá 1024²** salvo que se cree un modelo 1024 tipo "SDXS 512"
   (destilado y pequeño).
6. **¿Podría el driver de Mesa ser más estable?** — duda abierta.
7. **Cada modelo tiene su fuerte:** la imagen de gato en dibujo quedó genial;
   el realismo/artístico u otros estilos dependen del modelo — probar
   realismo en arte u otros estilos.

## 3. Próximos pasos propuestos por el usuario

1. **Mirar a LoRAs** (`--lora-model-dir`, `docs/models/lora.md`) — también
   `adetailer` que los usa.
2. **Denoising/img2img** (`--init-img`, `--strength`, `denoising_strength`)
   — receta para calidad sin ir a tantos steps desde cero.
3. **Superar el muro de 1 step / 256²:** llegar a más steps y 512² con cfg
   alto **sin que tarde tanto tanto** (ver sugerencias del agente en el
   análisis contrapunto §sugerencias).
4. Nueva build con optimizaciones (pendiente de decidir) — después mirar la
   versión actual de stable-diffusion.cpp.

## 4. Veredicto de calidad de la sesión

- **Vibrant Q8 superó a SDXL-Turbo** en estilo/detalle (zonas derretidas de
  Turbo en espejos/limpiaparabrisas).
- El derretido de Turbo: más culpa del uso a 1 step/256² (`ays`) que del
  modelo — coincidencia parcial con el análisis del agente (H18): allí se lo
  atribuye al scheduler; el usuario lo atribuye a la terquedad de solo
  256²/1 step. **Ambas cosas pueden ser ciertas.**
