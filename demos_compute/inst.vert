#version 450
// Test 05: instancing — 1 cubo indexado, N instancias vía SSBO + gl_InstanceIndex
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 col;

layout(set = 0, binding = 0, std430) readonly buffer Inst { vec4 inst[]; } ins;
// inst[i] = (x, y, z, escala)

layout(location = 0) out vec3 vCol;

void main(){
    vec4 t = ins.inst[gl_InstanceIndex];
    vec3 p = pos * t.w + vec3(t.x, t.y, t.z);
    float h = fract(float(gl_InstanceIndex) * 0.6180339887);
    vCol = col * (0.35 + 0.65 * h) + 0.15 * vec3(h, 1.0 - h, 0.5);
    gl_Position = vec4(p, 1.0);
}
