#version 450
// Test 06: interpolación A/B → frame intermedio (mismo píxel, input attachments)
// Mezcla 50/50 = estimador lineal óptimo para velocidad constante entre A y B.
layout(location = 0) out vec4 o;

layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput inA;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput inB;

void main(){
    vec3 a = subpassLoad(inA).rgb;
    vec3 b = subpassLoad(inB).rgb;
    o = vec4(mix(a, b, 0.5), 1.0);
}
