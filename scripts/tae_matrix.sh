#!/data/data/com.termux/files/usr/bin/bash
# T12 — Matriz taesdxl (1-4 pasos × 256²/512²) en nitrosd-vibrant q8 +
# control VAE completo a 512²/4steps y matriz SDXS (TAE integrado).
# Objetivo: ¿hay decodificadores más estables a 1-4 pasos? (ver sesion_clave)
set -u
cd /data/data/com.termux/files/home/stable-diffusion.cpp

M=models/nitrosd-vibrant_q8_0.gguf
TAE=models/vae/taesdxl.safetensors
SDXS=models/sdxs-512-tinySDdistilled_Q8_0.gguf
P="photorealistic blue sports car parked inside a modern garage, dramatic lighting, glossy paint reflections, concrete floor, tools on the wall, golden hour sunlight through open door, sharp details, 8k, high quality photograph, canon eos r5, 35mm lens"
N="blurry, low quality, deformed, cartoon, painting, drawing, abstract, text, watermark, logo, oversaturated, ugly, distorted, grainy"

summarize() { # log
  local L=$1
  grep -oE "sampling completed, taking [0-9.]+s" "$L" | tail -1
  grep -oE "decode_first_stage completed, taking [0-9.]+s" "$L" | tail -1
}

run_vibrant_tae() { # res steps
  local W=$1 S=$2
  local tag="tae_r${W}_s${S}"
  ./build-vulkan/bin/sd-cli -m "$M" --mmap --taesd "$TAE" \
    -p "$P" -n "$N" \
    --steps "$S" --cfg-scale 1 --scheduler sgm_uniform \
    --timestep-shift 500 -W "$W" -H "$W" --seed 42 \
    -o "models/${tag}.png" > "models/${tag}.log" 2>&1
  echo "[vibrant+taesdxl ${W}^2 ${S} steps] $(summarize models/${tag}.log)"
}

# --- A: matriz taesdxl 1-4 pasos ---
for s in 1 2 3 4; do run_vibrant_tae 256 "$s"; done
for s in 1 2 3 4; do run_vibrant_tae 512 "$s"; done

# --- B: control VAE completo (del gguf) 512² 4 steps, conv-direct vae=on ---
tag="fullvae_r512_s4"
./build-vulkan/bin/sd-cli -m "$M" --mmap \
  -p "$P" -n "$N" \
  --steps 4 --cfg-scale 1 --scheduler sgm_uniform \
  --timestep-shift 500 -W 512 -H 512 --seed 42 \
  --conv-direct auto,diffusion=off,vae=on \
  -o "models/${tag}.png" > "models/${tag}.log" 2>&1
echo "[full VAE 512^2 4 steps] $(summarize models/${tag}.log)"

# --- C: matriz SDXS (TAE integrado, sin --taesd) 1-4 pasos ---
run_sdxs() { # res steps
  local W=$1 S=$2
  local tag="sdxs_r${W}_s${S}"
  ./build-vulkan/bin/sd-cli -m "$SDXS" --mmap \
    -p "$P" -n "$N" \
    --steps "$S" --cfg-scale 1 --sampling-method dpm++2m \
    -W "$W" -H "$W" --seed 42 \
    -o "models/${tag}.png" > "models/${tag}.log" 2>&1
  echo "[sdxs ${W}^2 ${S} steps] $(summarize models/${tag}.log)"
}
for s in 1 2 3 4; do run_sdxs 256 "$s"; done
for s in 1 2 3 4; do run_sdxs 512 "$s"; done

echo MATRIX_DONE
