#version 450
// Test 06: escena con instancias animadas por push constant t (tiempo 0..1)
layout(location = 0) in vec3 pos;
layout(location = 0) out vec3 vCol;

layout(set = 0, binding = 0, std430) readonly buffer Inst { vec4 inst[]; } ins;
layout(push_constant) uniform PC { float t; float amp; } pc;

void main(){
    vec4 s = ins.inst[gl_InstanceIndex];
    float h = fract(float(gl_InstanceIndex) * 0.6180339887);
    // desplazamiento acumulado 0 en t=0 y ~amp en t=1 (un "frame" después)
    vec2 off = pc.amp * vec2(sin(3.0 * pc.t + h * 40.0) - sin(h * 40.0),
                             cos(2.1 * pc.t + h * 17.0) - cos(h * 17.0));
    vec3 p = pos * s.w + vec3(s.x + off.x, s.y + off.y, s.z);
    vCol = vec3(0.25 + 0.75 * h,
                0.30 + 0.60 * fract(h * 3.1),
                0.45 + 0.55 * fract(h * 7.7));
    gl_Position = vec4(p, 1.0);
}
