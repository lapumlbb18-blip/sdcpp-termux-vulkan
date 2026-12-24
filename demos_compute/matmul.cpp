// demos_compute/matmul.cpp — Test 01: matmul GPU (compute shader) vs CPU
// Uso: ./matmul <shader.spv> [N]
// Mide: timestamps GPU + wall-clock, GFLOP/s GPU vs CPU (1 y 8 hilos), verifica.
#define VK_USE_PLATFORM_XLIB_KHR  // no usado, pero evita warns si headers lo piden
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <thread>
#include <vector>
#include <fstream>
#include <string>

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

// ---------- CPU: matmul bloqueado (orden ikj, vectorizable) ----------
static void cpuMatmul(const float* A, const float* B, float* C, int N, int threads) {
    memset(C, 0, (size_t)N * N * sizeof(float));
    auto work = [&](int r0, int r1) {
        for (int i = r0; i < r1; i++) {
            float* c = C + (size_t)i * N;
            for (int k = 0; k < N; k++) {
                float aik = A[(size_t)i * N + k];
                const float* brow = B + (size_t)k * N;
                for (int j = 0; j < N; j++) c[j] += aik * brow[j];
            }
        }
    };
    if (threads <= 1) { work(0, N); return; }
    std::vector<std::thread> ts;
    int chunk = (N + threads - 1) / threads;
    for (int t = 0; t < threads; t++) {
        int r0 = t * chunk, r1 = std::min(N, r0 + chunk);
        if (r0 < r1) ts.emplace_back(work, r0, r1);
    }
    for (auto& th : ts) th.join();
}

static float gflops(int N, double ms) {
    return (2.0 * (double)N * N * N) / (ms * 1e6);
}

// ---------- GPU ----------
struct GpuBuf { VkBuffer buf; VkDeviceMemory mem; void* ptr; size_t size; };

static GpuBuf makeBuffer(VkDevice dev, VkPhysicalDevice phys, size_t size) {
    GpuBuf g{};
    g.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, nullptr, &g.buf) != VK_SUCCESS) die("vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, g.buf, &req);
    // UMA: buscamos HOST_VISIBLE|HOST_COHERENT
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t typeIdx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mp.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            (req.memoryTypeBits & (1u << i))) { typeIdx = i; break; }
    }
    if (typeIdx == UINT32_MAX) die("no hay memoria HOST_VISIBLE|COHERENT");
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = typeIdx;
    if (vkAllocateMemory(dev, &ai, nullptr, &g.mem) != VK_SUCCESS) die("vkAllocateMemory");
    vkBindBufferMemory(dev, g.buf, g.mem, 0);
    vkMapMemory(dev, g.mem, 0, size, 0, &g.ptr);
    return g;
}

// conversión f32→f16 con redondeo (para el modo f16io)
static uint16_t f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00);  // inf/nan
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t sh = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((mant + (1u << (sh - 1))) >> sh));
    }
    uint16_t h = (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
    if (mant & 0x1000) h++;
    return h;
}
static float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {  // subnormal → normal
            exp = 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            x = sign | ((uint32_t)(127 - 15 + exp) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000 | (mant << 13);
    } else {
        x = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &x, 4);
    return f;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "uso: %s <shader.spv> [N] [f16io]\n"
                        "  f16io: A/B/C en float16 en memoria (2 B/elemento)\n", argv[0]);
        return 1;
    }
    const char* spvPath = argv[1];
    int N = argc > 2 ? atoi(argv[2]) : 1024;
    bool f16io = argc > 3 && strcmp(argv[3], "f16io") == 0;
    if (N % 32) { fprintf(stderr, "N debe ser múltiplo de 32\n"); return 1; }

    // ----- instancia -----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "matmul-demo";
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
    for (auto d : devs) {  // preferimos GPU integrada/discreta sobre CPU
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
    }
    if (phys == VK_NULL_HANDLE && devCount > 0) phys = devs[0];
    if (phys == VK_NULL_HANDLE) die("sin GPUs");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("GPU: %s (tipo=%d) timestampPeriod=%.2f ns/tick\n",
           props.deviceName, props.deviceType, props.limits.timestampPeriod);

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qprops.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qCount; i++)
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    if (qfam == UINT32_MAX) die("sin cola de compute");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    // FP16: habilitar VK_KHR_shader_float16_int8 + storage 16-bit.
    // Sin habilitar shaderFloat16, los shaders con float16_t corren en camino
    // indefinido → el test FP16 de la sesión anterior medía ≈ FP32.
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &extCount, exts.data());
    bool haveF16 = false;
    for (auto& e : exts)
        if (!strcmp(e.extensionName, "VK_KHR_shader_float16_int8")) haveF16 = true;
    const char* devExt = "VK_KHR_shader_float16_int8";
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    s16.storageBuffer16BitAccess = VK_TRUE;
    s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    f16f.shaderFloat16 = VK_TRUE;
    f16f.shaderInt8 = VK_TRUE;
    f16f.pNext = &s16;
    if (haveF16) {
        dci.pNext = &f16f;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = &devExt;
    } else {
        fprintf(stderr, "AVISO: VK_KHR_shader_float16_int8 no disponible\n");
    }
    VkDevice dev;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) die("vkCreateDevice");
    printf("  shaderFloat16 habilitado: %s\n", haveF16 ? "SI" : "NO");
    VkQueue queue;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    // ----- datos -----
    size_t elemSz = f16io ? 2 : 4;
    size_t sz = (size_t)N * N * elemSz;
    std::vector<float> A(N * N), B(N * N);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    GpuBuf gA = makeBuffer(dev, phys, sz);
    GpuBuf gB = makeBuffer(dev, phys, sz);
    GpuBuf gC = makeBuffer(dev, phys, sz);
    if (f16io) {
        uint16_t* pa = (uint16_t*)gA.ptr;
        uint16_t* pb = (uint16_t*)gB.ptr;
        for (size_t i = 0; i < (size_t)N * N; i++) { pa[i] = f2h(A[i]); pb[i] = f2h(B[i]); }
    } else {
        memcpy(gA.ptr, A.data(), sz);
        memcpy(gB.ptr, B.data(), sz);
    }
    memset(gC.ptr, 0, sz);

    // ----- pipeline -----
    auto code = readSpv(spvPath);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code.size() * 4;
    smi.pCode = code.data();
    VkShaderModule sm;
    if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS) die("vkCreateShaderModule (¿ext float16 no soportada?)");

    VkDescriptorSetLayoutBinding binds[3]{};
    for (int i = 0; i < 3; i++) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 3;
    dslci.pBindings = binds;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipeline;
    if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != VK_SUCCESS)
        die("vkCreateComputePipelines");

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    vkAllocateDescriptorSets(dev, &dsai, &dset);
    VkDescriptorBufferInfo dbi[3]{{gA.buf, 0, sz}, {gB.buf, 0, sz}, {gC.buf, 0, sz}};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; i++) {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, nullptr);

    // ----- comandos -----
    VkCommandPoolCreateInfo cpci2{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci2.queueFamilyIndex = qfam;
    VkCommandPool cmdPool;
    vkCreateCommandPool(dev, &cpci2, nullptr, &cmdPool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qpool;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

    auto record = [&](bool withTs) {
        VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bb);
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask = 0;
        pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &pre, 0, nullptr, 0, nullptr);
        if (withTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, nullptr);
        uint32_t n = (uint32_t)N;
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t), &n);
        // workgroup 32×16 (C-tile 32 cols × 16 filas) — ambos shaders
        vkCmdDispatch(cmd, N / 32, N / 16, 1);
        if (withTs) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        post.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &post, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cmd);
    };

    // warmup (compila/lanza la primera vez)
    record(false);
    VkSubmitInfo si0{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si0.commandBufferCount = 1;
    si0.pCommandBuffers = &cmd;
    vkQueueSubmit(queue, 1, &si0, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkResetCommandBuffer(cmd, 0);

    // timed
    record(true);
    double t0 = now_ms();
    vkQueueSubmit(queue, 1, &si0, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    double t1 = now_ms();
    double wall = t1 - t0;

    uint64_t ts[2] = {0, 0};
    vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    double gpu_ms = (double)(ts[1] - ts[0]) * props.limits.timestampPeriod / 1e6;

    // ----- CPU -----
    std::vector<float> C(N * N);
    double cpu1 = now_ms();
    cpuMatmul(A.data(), B.data(), C.data(), N, 1);
    cpu1 = now_ms() - cpu1;
    int hw = (int)std::thread::hardware_concurrency();
    double cpu8 = now_ms();
    cpuMatmul(A.data(), B.data(), C.data(), N, hw);
    cpu8 = now_ms() - cpu8;

    // ----- verificación -----
    double maxErr = 0;
    for (size_t i = 0; i < (size_t)N * N; i++) {
        double cval = f16io ? (double)h2f(((uint16_t*)gC.ptr)[i]) : (double)((float*)gC.ptr)[i];
        double e = fabs(cval - (double)C[i]);
        double m = std::max(1.0, fabs((double)C[i]));
        maxErr = std::max(maxErr, e / m);
    }

    printf("N=%d %s  (%.2f GFLOP por dispatch)\n", N,
           f16io ? "[f16 IO+ALU]" : "", 2.0 * N * N * N / 1e9);
    printf("  GPU timestamps : %8.2f ms  -> %8.2f GFLOP/s\n", gpu_ms, gflops(N, gpu_ms));
    printf("  GPU wall-clock : %8.2f ms  (submit->idle, incluye overhead)\n", wall);
    printf("  CPU 1 hilo    : %8.2f ms  -> %8.2f GFLOP/s\n", cpu1, gflops(N, cpu1));
    printf("  CPU %d hilos    : %8.2f ms  -> %8.2f GFLOP/s\n", hw, cpu8, gflops(N, cpu8));
    printf("  speedup GPU/1t: %.2fx   GPU/%dt: %.2fx\n",
           cpu1 / gpu_ms, hw, cpu8 / gpu_ms);
    double tol = f16io ? 3e-2 : 1e-3;
    printf("  verificación   : error relativo máx = %.2e  %s (tol %.0e)\n",
           maxErr, maxErr < tol ? "OK" : "FALLO", tol);

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    for (GpuBuf* g : {&gA, &gB, &gC}) {
        vkUnmapMemory(dev, g->mem);
        vkDestroyBuffer(dev, g->buf, nullptr);
        vkFreeMemory(dev, g->mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return maxErr < tol ? 0 : 2;
}
