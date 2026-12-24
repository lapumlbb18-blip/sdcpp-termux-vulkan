// demos_compute/convbench.cpp — Test 04: conv 3×3 im2col+GEMM vs direct (Vulkan)
// Uso: ./convbench [W H cin cout]   (default 256 256 32 64)
// Mide con timestamps GPU por fase (im2col, GEMM, direct) y verifica las dos
// rutas contra una referencia CPU naive.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <fstream>
#include <thread>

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

struct GpuBuf { VkBuffer buf; VkDeviceMemory mem; void* ptr; size_t size; };
static GpuBuf makeBuffer(VkDevice dev, VkPhysicalDevice phys, size_t size) {
    GpuBuf g{}; g.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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

// ---------- referencia CPU naive (mismo orden de acumulación que los shaders) ----------
static void cpuConv(const float* in, const float* w, float* out,
                    int W, int H, int cin, int cout) {
    for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
        float* o = out + ((size_t)y * W + x) * cout;
        for (int oc = 0; oc < cout; oc++) {
            float sum = 0.0f;
            for (int ky = 0; ky < 3; ky++)
            for (int kx = 0; kx < 3; kx++) {
                int ix = x + kx - 1, iy = y + ky - 1;
                if (ix < 0) ix = 0; if (ix >= W) ix = W - 1;
                if (iy < 0) iy = 0; if (iy >= H) iy = H - 1;
                const float* s = in + ((size_t)iy * W + ix) * cin;
                int k = (ky * 3 + kx) * cin;
                for (int ic = 0; ic < cin; ic++)
                    sum += s[ic] * w[(k + ic) * cout + oc];
            }
            o[oc] = sum;
        }
    }
}

int main(int argc, char** argv) {
    int W = argc > 1 ? atoi(argv[1]) : 256;
    int H = argc > 2 ? atoi(argv[2]) : 256;
    int cin = argc > 3 ? atoi(argv[3]) : 32;
    int cout = argc > 4 ? atoi(argv[4]) : 64;
    size_t nIn = (size_t)W * H * cin;
    size_t nWt = (size_t)9 * cin * cout;
    size_t nMat = (size_t)W * H * 9 * cin;
    size_t nOut = (size_t)W * H * cout;

    // ---- instancia/dispositivo ----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "convbench"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) die("vkCreateInstance");
    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance, &devCount, nullptr);
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(instance, &devCount, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
    }
    if (phys == VK_NULL_HANDLE && devCount > 0) phys = devs[0];
    if (phys == VK_NULL_HANDLE) die("sin GPUs");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("GPU: %s\n", props.deviceName);

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qp(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qp.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qCount; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    if (qfam == UINT32_MAX) die("sin cola compute");
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) die("vkCreateDevice");
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    // ---- buffers + datos ----
    GpuBuf gIn = makeBuffer(dev, phys, nIn * 4);
    GpuBuf gWt = makeBuffer(dev, phys, nWt * 4);
    GpuBuf gMat = makeBuffer(dev, phys, nMat * 4);
    GpuBuf gA = makeBuffer(dev, phys, nOut * 4);
    GpuBuf gB = makeBuffer(dev, phys, nOut * 4);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float* in = (float*)gIn.ptr;
    float* wt = (float*)gWt.ptr;
    for (size_t i = 0; i < nIn; i++) in[i] = dist(rng);
    for (size_t i = 0; i < nWt; i++) wt[i] = dist(rng) * 0.05f;
    memset(gMat.ptr, 0, nMat * 4);
    memset(gA.ptr, 0, nOut * 4);
    memset(gB.ptr, 0, nOut * 4);

    // ---- 3 pipelines ----
    struct Path { const char* spv; int nbind; uint32_t pcSize; VkPipeline pipe;
                  VkPipelineLayout pl; VkDescriptorSet set; VkDescriptorSetLayout dsl; };
    Path paths[5] = {
        {"conv_im2col.comp.spv",  2, 3 * 4},
        {"conv_matmul.comp.spv",  3, 3 * 4},
        {"conv_direct.comp.spv",  3, 4 * 4},
        {"conv_direct2.comp.spv", 3, 4 * 4},
        {"conv_direct3.comp.spv", 3, 4 * 4},
    };
    VkDescriptorSetLayoutBinding bl[3];
    for (int i = 0; i < 3; i++) {
        bl[i] = {};
        bl[i].binding = i;
        bl[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bl[i].descriptorCount = 1;
        bl[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    for (int p = 0; p < 5; p++) {
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = paths[p].nbind; dslci.pBindings = bl;
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &paths[p].dsl) != VK_SUCCESS)
            die("dsl");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, paths[p].pcSize};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &paths[p].dsl;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &paths[p].pl) != VK_SUCCESS)
            die("pl");
        auto code = readSpv(paths[p].spv);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm;
        if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS)
            die("vkCreateShaderModule (¿spv?)");
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm; cpci.stage.pName = "main"; cpci.layout = paths[p].pl;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr,
                                     &paths[p].pipe) != VK_SUCCESS)
            die("vkCreateComputePipelines");
        vkDestroyShaderModule(dev, sm, nullptr);
    }

    // ---- descriptors: set0=im2col(in,mat) set1=gemm(mat,wt,A) set2=direct(in,wt,B) ----
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 5; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    for (int p = 0; p < 5; p++) {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &paths[p].dsl;
        vkAllocateDescriptorSets(dev, &dsai, &paths[p].set);
    }
    VkDescriptorBufferInfo bi[3];
    VkWriteDescriptorSet wr[3];
    auto wset = [&](Path& P, GpuBuf* b0, GpuBuf* b1, GpuBuf* b2) {
        GpuBuf* arr[3] = {b0, b1, b2};
        for (int i = 0; i < P.nbind; i++) {
            bi[i] = {arr[i]->buf, 0, arr[i]->size};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = P.set; wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, P.nbind, wr, 0, nullptr);
    };
    wset(paths[0], &gIn, &gMat, nullptr);
    wset(paths[1], &gMat, &gWt, &gA);
    wset(paths[2], &gIn, &gWt, &gB);
    wset(paths[3], &gIn, &gWt, &gB);   // direct v2 escribe el mismo buffer (matemáticas idénticas)
    wset(paths[4], &gIn, &gWt, &gB);   // direct v3 ídem (orden de suma distinto → error fp mínimo)

    // ---- command buffer ----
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
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 7;
    VkQueryPool qpool;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

    uint32_t gIm = (uint32_t)((size_t)W * H * 9 + 63) / 64;
    uint32_t gmX = (uint32_t)(cout + 31) / 32, gmY = (uint32_t)((size_t)W * H + 15) / 16;
    uint32_t gdX = (uint32_t)(W + 15) / 16, gdY = (uint32_t)(H + 15) / 16;

    struct { uint32_t w, h, cin; }   pcIm{(uint32_t)W, (uint32_t)H, (uint32_t)cin};
    struct { uint32_t m, k, n; }     pcGm{(uint32_t)(W*H), (uint32_t)(9*cin), (uint32_t)cout};
    struct { uint32_t w, h, cin, cout; } pcDi{(uint32_t)W, (uint32_t)H,
                                              (uint32_t)cin, (uint32_t)cout};

    auto record = [&](bool timed) {
        VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bb);
        if (timed) vkCmdResetQueryPool(cmd, qpool, 0, 7);
        VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        pre.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        pre.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &pre, 0, nullptr, 0, nullptr);
        auto barrierCS = [&]{
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &b, 0, nullptr, 0, nullptr);
        };
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 0);
        // im2col
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[0].pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[0].pl,
                                0, 1, &paths[0].set, 0, nullptr);
        vkCmdPushConstants(cmd, paths[0].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pcIm), &pcIm);
        vkCmdDispatch(cmd, gIm, 1, 1);
        barrierCS();
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 1);
        // gemm
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[1].pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[1].pl,
                                0, 1, &paths[1].set, 0, nullptr);
        vkCmdPushConstants(cmd, paths[1].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pcGm), &pcGm);
        vkCmdDispatch(cmd, gmX, gmY, 1);
        barrierCS();
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 2);
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 3);
        // direct
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[2].pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[2].pl,
                                0, 1, &paths[2].set, 0, nullptr);
        vkCmdPushConstants(cmd, paths[2].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pcDi), &pcDi);
        vkCmdDispatch(cmd, gdX, gdY, 1);
        barrierCS();
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 4);
        // direct v2 (misma salida que v1)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[3].pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[3].pl,
                                0, 1, &paths[3].set, 0, nullptr);
        vkCmdPushConstants(cmd, paths[3].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pcDi), &pcDi);
        vkCmdDispatch(cmd, (uint32_t)(W + 7) / 8, (uint32_t)(H + 7) / 8,
                      (uint32_t)(cout + 3) / 4);
        VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        post.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &post, 0, nullptr, 0, nullptr);
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 5);
        // direct v3 (ILP: 4 acumuladores; misma salida salvo orden de suma)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[4].pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, paths[4].pl,
                                0, 1, &paths[4].set, 0, nullptr);
        vkCmdPushConstants(cmd, paths[4].pl, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pcDi), &pcDi);
        vkCmdDispatch(cmd, (uint32_t)(W + 7) / 8, (uint32_t)(H + 7) / 8,
                      (uint32_t)(cout + 3) / 4);
        VkMemoryBarrier post2{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        post2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        post2.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0,
                             1, &post2, 0, nullptr, 0, nullptr);
        if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, 6);
        vkEndCommandBuffer(cmd);
    };

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

    // warmup
    record(false);
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);

    // timed ×3
    const int REPS = 3;
    double ts[7], acc[7] = {0,0,0,0,0,0,0};
    for (int r = 0; r < REPS; r++) {
        vkResetCommandBuffer(cmd, 0);
        record(true);
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        uint64_t raw[7];
        vkGetQueryPoolResults(dev, qpool, 0, 7, sizeof(raw), raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        for (int i = 0; i < 7; i++)
            ts[i] = (double)raw[i] * props.limits.timestampPeriod / 1e6;
        for (int i = 0; i < 7; i++) acc[i] += ts[i];
    }
    for (int i = 0; i < 7; i++) acc[i] /= REPS;

    double imcolMs = acc[1] - acc[0];
    double gemmMs = acc[2] - acc[1];
    double directMs = acc[4] - acc[3];
    double direct2Ms = acc[5] - acc[4];
    double direct3Ms = acc[6] - acc[5];
    double pathA = imcolMs + gemmMs;

    // ---- referencia CPU ----
    std::vector<float> cpuOut(nOut);
    double t0 = now_ms();
    cpuConv(in, wt, cpuOut.data(), W, H, cin, cout);
    double cpuMs = now_ms() - t0;

    // ---- verificación ----
    const float* A = (const float*)gA.ptr;
    const float* B = (const float*)gB.ptr;
    double meanA = 0, maxA = 0, meanB = 0, maxB = 0;
    for (size_t i = 0; i < nOut; i++) {
        double da = fabs((double)A[i] - (double)cpuOut[i]);
        double db = fabs((double)B[i] - (double)cpuOut[i]);
        meanA += da; meanB += db;
        if (da > maxA) maxA = da;
        if (db > maxB) maxB = db;
    }
    meanA /= nOut; meanB /= nOut;

    double gflop = 2.0 * (double)W * H * 9 * cin * cout / 1e9;
    printf("conv 3x3 %dx%d cin=%d cout=%d (%.2f GFLOP por ruta)\n",
           W, H, cin, cout, gflop);
    printf("  A: im2col        : %8.3f ms  -> %6.2f GFLOP/s\n",
           imcolMs, gflop * 1000.0 / imcolMs);
    printf("  A: GEMM          : %8.3f ms  -> %6.2f GFLOP/s\n",
           gemmMs, gflop * 1000.0 / gemmMs);
    printf("  A: im2col+GEMM   : %8.3f ms  -> %6.2f GFLOP/s\n",
           pathA, gflop * 1000.0 / pathA);
    printf("  B1: direct naive : %8.3f ms  -> %6.2f GFLOP/s\n",
           directMs, gflop * 1000.0 / directMs);
    printf("  B2: direct v2    : %8.3f ms  -> %6.2f GFLOP/s\n",
           direct2Ms, gflop * 1000.0 / direct2Ms);
    printf("  B3: direct v3 ILP: %8.3f ms  -> %6.2f GFLOP/s\n",
           direct3Ms, gflop * 1000.0 / direct3Ms);
    printf("  speedup A/B1     : %.2fx   A/B2: %.2fx   A/B3: %.2fx   B3/A: %.2fx\n",
           directMs / pathA, direct2Ms / pathA, direct3Ms / pathA,
           pathA / direct3Ms);
    printf("  CPU 1 hilo       : %8.1f ms  (ref)\n", cpuMs);
    printf("  verif A vs CPU   : mean=%.2e max=%.2e %s\n",
           meanA, maxA, meanA < 1e-4 && maxA < 1e-2 ? "OK" : "FALLO");
    printf("  verif B vs CPU   : mean=%.2e max=%.2e %s\n",
           meanB, maxB, meanB < 1e-4 && maxB < 1e-2 ? "OK" : "FALLO");

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    for (int p = 0; p < 3; p++) {
        vkDestroyPipeline(dev, paths[p].pipe, nullptr);
        vkDestroyPipelineLayout(dev, paths[p].pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, paths[p].dsl, nullptr);
    }
    for (GpuBuf* g : {&gIn, &gWt, &gMat, &gA, &gB}) {
        vkUnmapMemory(dev, g->mem);
        vkDestroyBuffer(dev, g->buf, nullptr);
        vkFreeMemory(dev, g->mem, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    bool ok = meanA < 1e-4 && maxA < 1e-2 && meanB < 1e-4 && maxB < 1e-2;
    return ok ? 0 : 2;
}
