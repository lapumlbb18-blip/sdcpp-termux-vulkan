// demos_compute/instbench.cpp — Test 05: GPU instancing sobre el metal (Vulkan)
// Raster offscreen (sin present): cubo indexado × N instancias, 3 estrategias:
//   I  = 1 draw instanced (vkCmdDrawIndexed con instanceCount=N)
//   D  = N draws de 1 instancia (grabación CPU — mide overhead de submit)
//   M  = multi-draw indirect (N cmds desde buffer — overhead en GPU)
// Uso: ./instbench [W H]
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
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
    if (!f) { fprintf(stderr, "FALLO: no existe %s (corr build.sh)\n", path); exit(1); }
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint32_t> code(sz / 4);
    f.read(reinterpret_cast<char*>(code.data()), sz);
    return code;
}

static const float VERTS[] = {
    // pos              col
    -0.5f,-0.5f, 0.5f,  1,0,0,   0.5f,-0.5f, 0.5f,  1,0,0,
     0.5f, 0.5f, 0.5f,  1,0,0,  -0.5f, 0.5f, 0.5f,  1,0,0,
     0.5f,-0.5f,-0.5f,  0,1,0,  -0.5f,-0.5f,-0.5f,  0,1,0,
    -0.5f, 0.5f,-0.5f,  0,1,0,   0.5f, 0.5f,-0.5f,  0,1,0,
     0.5f,-0.5f, 0.5f,  0,0,1,   0.5f,-0.5f,-0.5f,  0,0,1,
     0.5f, 0.5f,-0.5f,  0,0,1,   0.5f, 0.5f, 0.5f,  0,0,1,
    -0.5f,-0.5f,-0.5f,  1,1,0,  -0.5f,-0.5f, 0.5f,  1,1,0,
    -0.5f, 0.5f, 0.5f,  1,1,0,  -0.5f, 0.5f,-0.5f,  1,1,0,
    -0.5f, 0.5f, 0.5f,  1,0,1,   0.5f, 0.5f, 0.5f,  1,0,1,
     0.5f, 0.5f,-0.5f,  1,0,1,  -0.5f, 0.5f,-0.5f,  1,0,1,
    -0.5f,-0.5f,-0.5f,  0,1,1,   0.5f,-0.5f,-0.5f,  0,1,1,
     0.5f,-0.5f, 0.5f,  0,1,1,  -0.5f,-0.5f, 0.5f,  0,1,1,
};
static const uint16_t IDX[] = {
    0,1,2,0,2,3, 4,5,6,4,6,7, 8,9,10,8,10,11,
    12,13,14,12,14,15, 16,17,18,16,18,19, 20,21,22,20,22,23
};
static const int NIDX = 36, NVERTS = 24;

struct Buf { VkBuffer b; VkDeviceMemory m; void* p; size_t sz; };
static Buf mkBuf(VkDevice dev, VkPhysicalDevice phys, size_t sz, VkBufferUsageFlags u) {
    Buf g{};
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz; bi.usage = u; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bi, nullptr, &g.b) != VK_SUCCESS) die("vkCreateBuffer");
    VkMemoryRequirements req; vkGetBufferMemoryRequirements(dev, g.b, &req);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t ti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            (req.memoryTypeBits & (1u << i))) { ti = i; break; }
    if (ti == UINT32_MAX) die("sin memoria host-coherent");
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = ti;
    if (vkAllocateMemory(dev, &ai, nullptr, &g.m) != VK_SUCCESS) die("vkAllocateMemory");
    vkBindBufferMemory(dev, g.b, g.m, 0);
    vkMapMemory(dev, g.m, 0, sz, 0, &g.p);
    return g;
}

int main(int argc, char** argv) {
    int W = argc > 1 ? atoi(argv[1]) : 512;
    int H = argc > 2 ? atoi(argv[2]) : 512;
    const int MAXN = 1 << 20;   // 1M instancias

    // ---- instance/device con features de indirect ----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "instbench"; app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) die("vkCreateInstance");
    uint32_t dc = 0;
    vkEnumeratePhysicalDevices(instance, &dc, nullptr);
    std::vector<VkPhysicalDevice> devs(dc);
    vkEnumeratePhysicalDevices(instance, &dc, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (auto d : devs) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = d; break; }
    }
    if (phys == VK_NULL_HANDLE && dc > 0) phys = devs[0];
    if (phys == VK_NULL_HANDLE) die("sin GPUs");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("GPU: %s\n", props.deviceName);

    uint32_t qc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
    std::vector<VkQueueFamilyProperties> qp(qc);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qp.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qc; i++)
        if ((qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { qfam = i; break; }
    if (qfam == UINT32_MAX) die("sin cola graphics+compute");

    VkPhysicalDeviceFeatures supp{};
    vkGetPhysicalDeviceFeatures(phys, &supp);
    VkPhysicalDeviceFeatures feats{};
    feats.multiDrawIndirect = supp.multiDrawIndirect;
    feats.drawIndirectFirstInstance = supp.drawIndirectFirstInstance;
    printf("  multiDrawIndirect=%d drawIndirectFirstInstance=%d\n",
           (int)feats.multiDrawIndirect, (int)feats.drawIndirectFirstInstance);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &feats;
    VkDevice dev;
    VkResult dr = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) die("vkCreateDevice", dr);
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    // ---- buffers ----
    Buf vbuf = mkBuf(dev, phys, sizeof(VERTS), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vbuf.p, VERTS, sizeof(VERTS));
    Buf ibuf = mkBuf(dev, phys, sizeof(IDX), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    memcpy(ibuf.p, IDX, sizeof(IDX));
    Buf inst = mkBuf(dev, phys, (size_t)MAXN * 16,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> pos(-0.92f, 0.92f);
    std::uniform_real_distribution<float> esc(0.008f, 0.035f);
    float* ip = (float*)inst.p;
    for (int i = 0; i < MAXN; i++) {
        ip[i*4] = pos(rng); ip[i*4+1] = pos(rng);
        ip[i*4+2] = 0.0f;   ip[i*4+3] = esc(rng);
    }
    // indirect: comandos {indexCount, instanceCount, firstIndex, vertexOffset, firstInstance}
    size_t nInd = MAXN;
    Buf indir = mkBuf(dev, phys, nInd * sizeof(VkDrawIndexedIndirectCommand),
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    VkDrawIndexedIndirectCommand* ic =
        (VkDrawIndexedIndirectCommand*)indir.p;
    for (uint32_t i = 0; i < (uint32_t)nInd; i++)
        ic[i] = {NIDX, 1, 0, 0, i};

    // ---- imagen offscreen + render pass ----
    VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imci.imageType = VK_IMAGE_TYPE_2D;
    imci.format = VK_FORMAT_R8G8B8A8_UNORM;
    imci.extent = {(uint32_t)W, (uint32_t)H, 1};
    imci.mipLevels = 1; imci.arrayLayers = 1;
    imci.samples = VK_SAMPLE_COUNT_1_BIT;
    imci.tiling = VK_IMAGE_TILING_OPTIMAL;
    imci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage img;
    if (vkCreateImage(dev, &imci, nullptr, &img) != VK_SUCCESS) die("vkCreateImage");
    VkMemoryRequirements ireq; vkGetImageMemoryRequirements(dev, img, &ireq);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t iti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags &
             (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) &&
            (ireq.memoryTypeBits & (1u << i))) { iti = i; break; }
    if (iti == UINT32_MAX) iti = 0;
    VkMemoryAllocateInfo iai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    iai.allocationSize = ireq.size; iai.memoryTypeIndex = iti;
    VkDeviceMemory imem;
    if (vkAllocateMemory(dev, &iai, nullptr, &imem) != VK_SUCCESS) die("alloc imagen");
    vkBindImageMemory(dev, img, imem, 0);

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView iview;
    vkCreateImageView(dev, &ivci, nullptr, &iview);

    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference aref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1; sub.pColorAttachments = &aref;
    VkSubpassDependency dep{};
    dep.srcSubpass = 0; dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1; rpci.pAttachments = &att;
    rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1; rpci.pDependencies = &dep;
    VkRenderPass rpass;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &rpass) != VK_SUCCESS) die("renderPass");

    VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fci.renderPass = rpass; fci.attachmentCount = 1; fci.pAttachments = &iview;
    fci.width = W; fci.height = H; fci.layers = 1;
    VkFramebuffer fbo;
    if (vkCreateFramebuffer(dev, &fci, nullptr, &fbo) != VK_SUCCESS) die("framebuffer");

    // ---- readback buffer ----
    Buf rbuf = mkBuf(dev, phys, (size_t)W * H * 4,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // ---- pipeline ----
    auto mod = [&](const char* p, VkShaderStageFlagBits) {
        auto code = readSpv(p);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm;
        if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS)
            die("vkCreateShaderModule");
        return sm;
    };
    VkShaderModule sv = mod("inst.vert.spv", VK_SHADER_STAGE_VERTEX_BIT);
    VkShaderModule sf = mod("inst.frag.spv", VK_SHADER_STAGE_FRAGMENT_BIT);

    VkDescriptorSetLayoutBinding dslb{};
    dslb.binding = 0; dslb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dslb.descriptorCount = 1; dslb.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &dslb;
    VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) != VK_SUCCESS) die("pipeLayout");

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_VERTEX_BIT, sv, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_FRAGMENT_BIT, sf, "main", nullptr},
    };
    VkVertexInputBindingDescription vbind{0, 24, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattr[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
    };
    VkPipelineVertexInputStateCreateInfo vvis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vvis.vertexBindingDescriptionCount = 1; vvis.pVertexBindingDescriptions = &vbind;
    vvis.vertexAttributeDescriptionCount = 2; vvis.pVertexAttributeDescriptions = vattr;
    VkPipelineInputAssemblyStateCreateInfo ias{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1; vps.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1; cbs.pAttachments = &cba;
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dys{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dys.dynamicStateCount = 2; dys.pDynamicStates = dyn;
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2; gpci.pStages = stages;
    gpci.pVertexInputState = &vvis;
    gpci.pInputAssemblyState = &ias;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cbs;
    gpci.pDynamicState = &dys;
    gpci.layout = pl; gpci.renderPass = rpass; gpci.subpass = 0;
    VkPipeline pipe;
    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe)
        != VK_SUCCESS) die("vkCreateGraphicsPipelines");

    // ---- descriptors ----
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset;
    vkAllocateDescriptorSets(dev, &dsai, &dset);
    VkDescriptorBufferInfo dbi{inst.b, 0, (size_t)MAXN * 16};
    VkWriteDescriptorSet wd{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wd.dstSet = dset; wd.dstBinding = 0; wd.descriptorCount = 1;
    wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wd.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &wd, 0, nullptr);

    // ---- command pool + queries ----
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfam; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool;
    vkCreateCommandPool(dev, &cpci, nullptr, &cpool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
    VkQueryPool qpool;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

    // ---- grabación de un escenario ----
    // type: 'I' instanced, 'D' draws, 'M' multi indirect
    struct Result { double recMs, gpuMs, wallMs; long pix; long long ticks; };
    long long lastTicks = 0;
    auto run = [&](char type, int N) -> Result {
        double t0 = now_ms();
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bb);
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        VkClearValue clr{{{0.f, 0.f, 0.f, 1.f}}};
        VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi.renderPass = rpass; rpbi.framebuffer = fbo;
        rpbi.renderArea = {{0, 0}, {(uint32_t)W, (uint32_t)H}};
        rpbi.clearValueCount = 1; rpbi.pClearValues = &clr;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
        VkRect2D sc{{0, 0}, {(uint32_t)W, (uint32_t)H}};
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl,
                                0, 1, &dset, 0, nullptr);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.b, &off);
        vkCmdBindIndexBuffer(cmd, ibuf.b, 0, VK_INDEX_TYPE_UINT16);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
        if (type == 'I') {
            vkCmdDrawIndexed(cmd, NIDX, (uint32_t)N, 0, 0, 0);
        } else if (type == 'D') {
            for (int i = 0; i < N; i++)
                vkCmdDrawIndexed(cmd, NIDX, 1, 0, 0, (uint32_t)i);
        } else {
            // multiDrawIndirect no soportado en este driver → indirecto por draw (count=1)
            VkDeviceSize stride = sizeof(VkDrawIndexedIndirectCommand);
            for (int i = 0; i < N; i++)
                vkCmdDrawIndexedIndirect(cmd, indir.b, (VkDeviceSize)i * stride,
                                         1, stride);
        }
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, qpool, 1);
        vkCmdEndRenderPass(cmd);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 1);
        // readback
        VkBufferImageCopy cpy{};
        cpy.bufferRowLength = 0; cpy.bufferImageHeight = 0;
        cpy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cpy.imageOffset = {0, 0, 0};
        cpy.imageExtent = {(uint32_t)W, (uint32_t)H, 1};
        vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                               rbuf.b, 1, &cpy);
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(cmd);
        double recMs = now_ms() - t0;

        double w0 = now_ms();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
        double wallMs = now_ms() - w0;

        uint64_t raw[2] = {0, 0};
        vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(raw), raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        double gpuMs = (double)(raw[1] - raw[0]) * props.limits.timestampPeriod / 1e6;
        lastTicks = (long long)(raw[1] - raw[0]);

        long pix = 0;
        const unsigned char* px = (const unsigned char*)rbuf.p;
        size_t np = (size_t)W * H;
        for (size_t i = 0; i < np; i++)
            if (px[i*4] | px[i*4+1] | px[i*4+2]) pix++;
        return {recMs, gpuMs, wallMs, pix, lastTicks};
    };

    printf("\n%-8s %9s %12s %10s %9s %10s %8s %10s\n",
           "caso", "N", "record(ms)", "GPU(ms)", "ticks", "wall(ms)",
           "us/inst", "pixeles");
    struct Case { char t; int n; const char* name; };
    Case cases[] = {
        {'I', 1000, "inst"}, {'I', 10000, "inst"}, {'I', 100000, "inst"},
        {'I', 1000000, "inst"},
        {'D', 1000, "draws"}, {'D', 10000, "draws"}, {'D', 100000, "draws"},
        {'M', 10000, "indir"}, {'M', 100000, "indir"}, {'M', 1000000, "indir"},
    };
    for (auto& c : cases) {
        run(c.t, c.n);   // warmup
        Result a = run(c.t, c.n);
        Result b = run(c.t, c.n);
        double gpu = (a.gpuMs + b.gpuMs)/2;
        long long tk = (a.ticks + b.ticks)/2;
        double rec = (a.recMs + b.recMs)/2;
        double wall = (a.wallMs + b.wallMs)/2;
        printf("%-8s %9d %12.2f %10.3f %9lld %10.2f %8.3f %10ld%s\n",
               c.name, c.n, rec, gpu, tk, wall, wall * 1000.0 / c.n, b.pix,
               b.pix == 0 ? "  FALLO(pixeles)" : "");
    }
    printf("\nNota: record = tiempo CPU de grabar los draws; GPU = timestamps "
           "COLOR_ATTACHMENT_OUTPUT;\nwall = submit+idle (incluye readback).\n");

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sv, nullptr);
    vkDestroyShaderModule(dev, sf, nullptr);
    vkDestroyFramebuffer(dev, fbo, nullptr);
    vkDestroyRenderPass(dev, rpass, nullptr);
    vkDestroyImageView(dev, iview, nullptr);
    vkDestroyImage(dev, img, nullptr);
    vkFreeMemory(dev, imem, nullptr);
    for (Buf* g : {&vbuf, &ibuf, &inst, &indir, &rbuf}) {
        vkUnmapMemory(dev, g->m);
        vkDestroyBuffer(dev, g->b, nullptr);
        vkFreeMemory(dev, g->m, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
