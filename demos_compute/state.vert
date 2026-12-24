#version 450
// Test 09: mismo cubo, 1 instancia por draw (firstInstance selecciona SSBO)
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 col;

layout(set = 0, binding = 0, std430) readonly buffer Inst { vec4 inst[]; } ins;

layout(push_constant) uniform PC { uint idx; } pc;

layout(location = 0) out vec3 vCol;

void main(){
    vec4 t = ins.inst[pc.idx];
    vec3 p = pos * t.w + vec3(t.x, t.y, t.z);
    float h = fract(float(pc.idx) * 0.6180339887);
    vCol = col * (0.35 + 0.65 * h);
    gl_Position = vec4(p, 1.0);
}
