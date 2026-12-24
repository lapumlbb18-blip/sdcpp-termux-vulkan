// demos_compute/raymarch.cpp — Test 03: ray marching SDF GPU vs CPU (ALU-bound)
// Uso: ./raymarch <shader.spv> [W H steps]   (default 512 512 128)
// Mide: timestamps GPU + wall-clock; CPU 1 hilo y N hilos; verifica contra
// referencia CPU (mean abs diff) y guarda PPM.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <vector>
#include <fstream>
#include <string>
#include <algorithm>

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(
        steady_clock::now().time_since_epoch()).count();
}
static void die(const char* msg, VkResult r = VK_SUCCESS) {
    fprintf(stderr, "FALLO: %s (VkResult=%d)\n", msg, r);
    exit(1);
}
static std::vector<uint32_t> readSpv(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) die("no se pudo abrir el .spv");
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read(reinterpret_cast<char*>(code.data()), sz);
    return code;
}

// ============ referencia CPU (mismo algoritmo que el shader) ============
struct V3 { float x, y, z; };
static inline V3 v3(float x, float y, float z){ return {x,y,z}; }
static inline V3 vadd(V3 a, V3 b){ return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static inline V3 vsub(V3 a, V3 b){ return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static inline V3 vmul(V3 a, float s){ return {a.x*s, a.y*s, a.z*s}; }
static inline float vdot(V3 a, V3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline V3 vcross(V3 a, V3 b){
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x}; }
static inline float vlen(V3 a){ return sqrtf(vdot(a,a)); }
static inline V3 vnorm(V3 a){ float l = vlen(a); return vmul(a, 1.0f/l); }
static inline float clampf(float x, float a, float b){
    return x < a ? a : (x > b ? b : x); }

static float sdSphereC(V3 p, float r){ return vlen(p) - r; }
static float sdBoxC(V3 p, V3 b){
    float qx = fabsf(p.x)-b.x, qy = fabsf(p.y)-b.y, qz = fabsf(p.z)-b.z;
    float mx = fmaxf(qx, 0.0f), my = fmaxf(qy, 0.0f), mz = fmaxf(qz, 0.0f);
    return sqrtf(mx*mx + my*my + mz*mz) +
           fminf(fmaxf(qx, fmaxf(qy, qz)), 0.0f);
}
static float sdTorusC(V3 p, float R, float r){
    float q = sqrtf(p.x*p.x + p.z*p.z) - R;
    return sqrtf(q*q + p.y*p.y) - r;
}
static float mapC(V3 p){
    float d = p.y;
    d = fminf(d, sdSphereC(vsub(p, v3(0,0.6f,0)), 0.6f));
    d = fminf(d, sdBoxC(vsub(p, v3(1.8f,0.5f,-1.2f)), v3(0.5f,0.5f,0.5f)));
    d = fminf(d, sdTorusC(vsub(p, v3(-1.8f,0.25f,-1.0f)), 0.7f, 0.25f));
    d = fminf(d, sdSphereC(vsub(p, v3(-0.9f,0.35f,1.3f)), 0.35f));
    d = fminf(d, sdBoxC(vsub(p, v3(0.6f,0.3f,1.9f)), v3(0.3f,0.3f,0.3f)));
    return d;
}
static V3 calcNormalC(V3 p){
    const float e = 0.0015f;
    V3 r = v3(mapC(vadd(p, v3(e,0,0))) - mapC(vsub(p, v3(e,0,0))),
              mapC(vadd(p, v3(0,e,0))) - mapC(vsub(p, v3(0,e,0))),
              mapC(vadd(p, v3(0,0,e))) - mapC(vsub(p, v3(0,0,e))));
    return vnorm(r);
}
static float softShadowC(V3 ro, V3 rd){
    float res = 1.0f, t = 0.05f;
    for (int i = 0; i < 32; i++){
        float h = mapC(vadd(ro, vmul(rd, t)));
        res = fminf(res, 10.0f * h / t);
        t += clampf(h, 0.02f, 0.5f);
        if (res < 0.005f || t > 12.0f) break;
    }
    return clampf(res, 0.0f, 1.0f);
}
static float calcAOC(V3 p, V3 n){
    float occ = 0.0f, sca = 1.0f;
    for (int i = 0; i < 5; i++){
        float h = 0.02f + 0.12f * (float)i;
        float d = mapC(vadd(p, vmul(n, h)));
        occ += (h - d) * sca;
        sca *= 0.85f;
    }
    return clampf(1.0f - 2.5f * occ, 0.0f, 1.0f);
}
static inline float mixf(float a, float b, float t){ return a + (b-a)*t; }

static void cpuRaymarch(float* out, int W, int H, uint32_t steps, int threads){
    auto work = [&](int y0, int y1){
        for (int y = y0; y < y1; y++){
            for (int x = 0; x < W; x++){
                float u = (2.0f*x - W) / (float)H;
                float v = (2.0f*y - H) / (float)H;
                V3 ro = v3(0, 2.2f, 6.0f), ta = v3(0, 0.4f, 0.0f);
                V3 cw = vnorm(vsub(ta, ro));
                V3 cu = vnorm(vcross(cw, v3(0,1,0)));
                V3 cv = vcross(cu, cw);
                V3 rd = vnorm(vadd(vadd(vmul(cu, u), vmul(cv, v)),
                                   vmul(cw, 1.6f)));
                float t = 0.0f; bool hit = false;
                for (uint32_t i = 0; i < steps; i++){
                    float h = mapC(vadd(ro, vmul(rd, t)));
                    if (h < 0.0015f * t) { hit = true; break; }
                    t += h;
                    if (t > 40.0f) break;
                }
                float r, g, b;
                if (!hit){
                    float k = clampf(rd.y * 1.4f + 0.3f, 0.0f, 1.0f);
                    r = mixf(0.55f, 0.08f, k);
                    g = mixf(0.7f, 0.12f, k);
                    b = mixf(0.95f, 0.25f, k);
                } else {
                    V3 pos = vadd(ro, vmul(rd, t));
                    V3 n = calcNormalC(pos);
                    V3 lig = vnorm(v3(-0.5f, 0.8f, -0.3f));
                    float dif = clampf(vdot(n, lig), 0.0f, 1.0f);
                    float sha = softShadowC(vadd(pos, vmul(n, 0.01f)), lig);
                    float ao = calcAOC(pos, n);
                    float sky = clampf(0.5f + 0.5f*n.y, 0.0f, 1.0f);
                    float linr = 1.0f*2.2f*dif*sha + 0.25f*1.2f*sky*ao;
                    float ling = 0.9f*2.2f*dif*sha + 0.35f*1.2f*sky*ao;
                    float linb = 0.75f*2.2f*dif*sha + 0.5f*1.2f*sky*ao;
                    float fx = pos.x*0.5f + pos.z*0.5f;
                    float fr = fx - floorf(fx);
                    float mr = fr >= 0.5f ? 0.7f : 0.32f;
                    float mg = fr >= 0.5f ? 0.35f : 0.34f;
                    float mb = fr >= 0.5f ? 0.2f : 0.36f;
                    float cr = mr*linr, cg = mg*ling, cb = mb*linb;
                    cr = cr/(cr+0.6f); cg = cg/(cg+0.6f); cb = cb/(cb+0.6f);
                    r = powf(cr, 1.0f/2.2f);
                    g = powf(cg, 1.0f/2.2f);
                    b = powf(cb, 1.0f/2.2f);
                }
                float* p = out + ((size_t)y*W + x)*4;
                p[0]=r; p[1]=g; p[2]=b; p[3]=1.0f;
            }
        }
    };
    if (threads <= 1){ work(0, H); return; }
    std::vector<std::thread> ts;
    int chunk = (H + threads - 1) / threads;
    for (int t = 0; t < threads; t++){
        int y0 = t*chunk, y1 = std::min(H, y0+chunk);
        if (y0 < y1) ts.emplace_back(work, y0, y1);
    }
    for (auto& th : ts) th.join();
}

static void savePPM(const char* path, const float* img, int W, int H){
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int y = H-1; y >= 0; y--)
        for (int x = 0; x < W; x++){
            const float* p = img + ((size_t)y*W + x)*4;
            for (int c = 0; c < 3; c++){
                float v = p[c] < 0 ? 0 : (p[c] > 1 ? 1 : p[c]);
                fputc((int)(v*255.0f + 0.5f), f);
            }
        }
    fclose(f);
}

// ============ Vulkan ============
struct GpuBuf { VkBuffer buf; VkDeviceMemory mem; void* ptr; size_t size; };
static GpuBuf makeBuffer(VkDevice dev, VkPhysicalDevice phys, size_t size){
    GpuBuf g{}; g.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, nullptr, &g.buf) != VK_SUCCESS) die("vkCreateBuffer");
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, g.buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t typeIdx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            (req.memoryTypeBits & (1u << i))) { typeIdx = i; break; }
    if (typeIdx == UINT32_MAX) die("sin memoria HOST_VISIBLE|COHERENT");
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = typeIdx;
    if (vkAllocateMemory(dev, &ai, nullptr, &g.mem) != VK_SUCCESS) die("vkAllocateMemory");
    vkBindBufferMemory(dev, g.buf, g.mem, 0);
    vkMapMemory(dev, g.mem, 0, size, 0, &g.ptr);
    return g;
}

int main(int argc, char** argv){
    if (argc < 2){ fprintf(stderr, "uso: %s <shader.spv> [W H steps]\n", argv[0]); return 1; }
    const char* spvPath = argv[1];
    int W = argc > 2 ? atoi(argv[2]) : 512;
    int H = argc > 3 ? atoi(argv[3]) : 512;
    uint32_t steps = argc > 4 ? (uint32_t)atoi(argv[4]) : 128;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "raymarch-demo";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) die("vkCreateInstance");
    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto d : devs){
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU){ phys = d; break; }
    }
    if (phys == VK_NULL_HANDLE && devCount > 0) phys = devs[0];
    if (phys == VK_NULL_HANDLE) die("sin GPUs");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qp(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qp.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qCount; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT){ qfam = i; break; }
    if (qfam == UINT32_MAX) die("sin cola compute");
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) die("vkCreateDevice");
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    size_t imgSz = (size_t)W * H * 4 * sizeof(float);
    GpuBuf gOut = makeBuffer(dev, phys, imgSz);
    memset(gOut.ptr, 0, imgSz);

    auto code = readSpv(spvPath);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size()*4; smi.pCode = code.data();
    VkShaderModule sm;
    if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS)
        die("vkCreateShaderModule");

    VkDescriptorSetLayoutBinding binds{};
    binds.binding = 0; binds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds.descriptorCount = 1; binds.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &binds;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 3*sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = pl;
    VkPipeline pipeline;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline)
        != VK_SUCCESS) die("vkCreateComputePipelines");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    vkAllocateDescriptorSets(dev, &dsai, &dset);
    VkDescriptorBufferInfo dbi{gOut.buf, 0, imgSz};
    VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wd.dstSet = dset; wd.dstBinding = 0; wd.descriptorCount = 1;
    wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &wd, 0, nullptr);

    VkCommandPoolCreateInfo cpci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci2.queueFamilyIndex = qfam;
    VkCommandPool cmdPool;
    vkCreateCommandPool(dev, &cpci2, nullptr, &cmdPool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
    VkQueryPool qpool;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

    struct { uint32_t w, h, steps; } pc{(uint32_t)W, (uint32_t)H, steps};

    auto record = [&](bool withTs){
        VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bb);
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask = 0;
        pre.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &pre, 0, nullptr, 0, nullptr);
        if (withTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                0, 1, &dset, 0, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (W + 7)/8, (H + 7)/8, 1);
        if (withTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        post.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &post, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cmd);
    };

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

    // warmup
    record(false);
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkResetCommandBuffer(cmd, 0);

    // timed
    record(true);
    double t0 = now_ms();
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    double wall = now_ms() - t0;
    uint64_t ts[2] = {0,0};
    vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    double gpu_ms = (double)(ts[1]-ts[0]) * props.limits.timestampPeriod / 1e6;

    // CPU reference
    std::vector<float> cpu((size_t)W*H*4);
    int hw = (int)std::thread::hardware_concurrency();
    double c1 = now_ms();
    cpuRaymarch(cpu.data(), W, H, steps, 1);
    c1 = now_ms() - c1;
    std::vector<float> cpuN((size_t)W*H*4);
    double c8 = now_ms();
    cpuRaymarch(cpuN.data(), W, H, steps, hw);
    c8 = now_ms() - c8;

    // verificación GPU vs CPU
    const float* g = (const float*)gOut.ptr;
    double mean = 0, mx = 0;
    size_t n = (size_t)W*H*4;
    for (size_t i = 0; i < n; i++){
        double d = fabs((double)g[i] - (double)cpu[i]);
        mean += d; if (d > mx) mx = d;
    }
    mean /= n;

    char ppm[96];
    snprintf(ppm, sizeof ppm, "raymarch_gpu_%d_%u.ppm", W, steps);
    savePPM(ppm, g, W, H);

    double mp = (double)W*H/1e6;
    printf("raymarch %dx%d steps=%u  (%.2f Mpx)\n", W, H, steps, mp);
    printf("  GPU timestamps : %8.2f ms  (%.3f ms/Mpx)\n", gpu_ms, gpu_ms/mp);
    printf("  GPU wall-clock : %8.2f ms\n", wall);
    printf("  CPU 1 hilo    : %8.2f ms  (%.2f ms/Mpx)\n", c1, c1/mp);
    printf("  CPU %d hilos    : %8.2f ms  (%.2f ms/Mpx)\n", hw, c8, c8/mp);
    printf("  speedup GPU/1t: %.2fx   GPU/%dt: %.2fx\n", c1/gpu_ms, hw, c8/gpu_ms);
    printf("  verificación  : mean=%.4f max=%.3f  %s   [%s]\n",
           mean, mx, (mean < 0.02 && mx < 0.5) ? "OK" : "FALLO", ppm);

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkUnmapMemory(dev, gOut.mem);
    vkDestroyBuffer(dev, gOut.buf, nullptr);
    vkFreeMemory(dev, gOut.mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return (mean < 0.02 && mx < 0.5) ? 0 : 2;
}
