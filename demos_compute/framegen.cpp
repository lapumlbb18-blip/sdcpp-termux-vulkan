// demos_compute/framegen.cpp — Test 06: frame generation sobre el metal (Vulkan)
// Escena instanced renderizada en A (t=0) y B (t=1); se genera el frame
// intermedio (t=0.5) de 2 formas:
//   · interpolación barata (lerp de A y B vía input attachments, 1 pass)
//   · render de referencia real (Mid) para medir coste y calidad (PSNR)
// Uso: ./framegen [W H instancias]   (default 720 1280 100000)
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
    fprintf(stderr, "FALLO: %s (VkResult=%d)\n", msg, (int)r);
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
static const int NIDX = 36;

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

struct Img { VkImage img; VkDeviceMemory mem; VkImageView view; };
static Img mkImg(VkDevice dev, VkPhysicalDevice phys, uint32_t W, uint32_t H,
                 VkImageUsageFlags usage) {
    Img I{};
    VkImageCreateInfo imci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imci.imageType = VK_IMAGE_TYPE_2D;
    imci.format = VK_FORMAT_R8G8B8A8_UNORM;
    imci.extent = {W, H, 1};
    imci.mipLevels = 1; imci.arrayLayers = 1;
    imci.samples = VK_SAMPLE_COUNT_1_BIT;
    imci.tiling = VK_IMAGE_TILING_OPTIMAL;
    imci.usage = usage;
    imci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(dev, &imci, nullptr, &I.img) != VK_SUCCESS) die("vkCreateImage");
    VkMemoryRequirements req; vkGetImageMemoryRequirements(dev, I.img, &req);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t ti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (req.memoryTypeBits & (1u << i))) { ti = i; break; }
    if (ti == UINT32_MAX) ti = 0;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size; ai.memoryTypeIndex = ti;
    if (vkAllocateMemory(dev, &ai, nullptr, &I.mem) != VK_SUCCESS) die("alloc imagen");
    vkBindImageMemory(dev, I.img, I.mem, 0);
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = I.img; ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(dev, &ivci, nullptr, &I.view) != VK_SUCCESS) die("imageView");
    return I;
}

int main(int argc, char** argv) {
    uint32_t W = argc > 1 ? (uint32_t)atoi(argv[1]) : 720;
    uint32_t H = argc > 2 ? (uint32_t)atoi(argv[2]) : 1280;
    int N = argc > 3 ? atoi(argv[3]) : 100000;
    // amp = desplazamiento máximo (NDC) entre A (t=0) y B (t=1):
    //   0.03 ≈ movimiento típico de un frame a 60 fps, 0.15 = muy rápido
    float amp = argc > 4 ? (float)atof(argv[4]) : 0.03f;

    // ---- instance/device ----
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "framegen"; app.apiVersion = VK_API_VERSION_1_1;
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
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev;
    VkResult dr = vkCreateDevice(phys, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) die("vkCreateDevice", dr);
    VkQueue queue; vkGetDeviceQueue(dev, qfam, 0, &queue);

    // ---- imágenes: A (t=0), B (t=1), MID (t=0.5, referencia), FG (lerp) ----
    VkImageUsageFlags iu = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    Img imgA  = mkImg(dev, phys, W, H, iu);
    Img imgB  = mkImg(dev, phys, W, H, iu);
    Img imgMid= mkImg(dev, phys, W, H, iu);
    Img imgFG = mkImg(dev, phys, W, H, iu);

    // ---- render pass de escena (1 color) ----
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkAttachmentReference aref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1; sub.pColorAttachments = &aref;
    VkSubpassDependency dep{};
    dep.srcSubpass = 0; dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1; rpci.pAttachments = &att;
    rpci.subpassCount = 1; rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1; rpci.pDependencies = &dep;
    VkRenderPass rpScene;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &rpScene) != VK_SUCCESS) die("rpScene");

    // ---- render pass de lerp (2 input attachments + 1 color) ----
    VkAttachmentDescription atts3[3] = {
        // A, B: leídos como input attachments (layout ya SHADER_READ_ONLY)
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
         VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
         VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        // FG: salida
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT,
         VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
         VK_IMAGE_LAYOUT_UNDEFINED,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkAttachmentReference inRefs[2] = {
        {0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {1, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkAttachmentReference colRef{2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub3{};
    sub3.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub3.inputAttachmentCount = 2; sub3.pInputAttachments = inRefs;
    sub3.colorAttachmentCount = 1; sub3.pColorAttachments = &colRef;
    VkSubpassDependency deps3[2] = {
        {VK_SUBPASS_EXTERNAL, 0,
         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_INPUT_ATTACHMENT_READ_BIT,
         0},
        {0, VK_SUBPASS_EXTERNAL,
         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
         0},
    };
    VkRenderPassCreateInfo rpci3{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci3.attachmentCount = 3; rpci3.pAttachments = atts3;
    rpci3.subpassCount = 1; rpci3.pSubpasses = &sub3;
    rpci3.dependencyCount = 2; rpci3.pDependencies = deps3;
    VkRenderPass rpLerp;
    if (vkCreateRenderPass(dev, &rpci3, nullptr, &rpLerp) != VK_SUCCESS) die("rpLerp");

    // ---- framebuffers ----
    auto mkFb = [&](VkRenderPass rp, uint32_t natt, VkImageView* vs) {
        VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fci.renderPass = rp; fci.attachmentCount = natt; fci.pAttachments = vs;
        fci.width = W; fci.height = H; fci.layers = 1;
        VkFramebuffer f;
        if (vkCreateFramebuffer(dev, &fci, nullptr, &f) != VK_SUCCESS) die("framebuffer");
        return f;
    };
    VkFramebuffer fbA   = mkFb(rpScene, 1, &imgA.view);
    VkFramebuffer fbB   = mkFb(rpScene, 1, &imgB.view);
    VkFramebuffer fbMid = mkFb(rpScene, 1, &imgMid.view);
    VkImageView lerpVs[3] = {imgA.view, imgB.view, imgFG.view};
    VkFramebuffer fbLerp = mkFb(rpLerp, 3, lerpVs);

    // ---- buffers ----
    Buf vbuf = mkBuf(dev, phys, sizeof(VERTS), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    memcpy(vbuf.p, VERTS, sizeof(VERTS));
    Buf ibuf = mkBuf(dev, phys, sizeof(IDX), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    memcpy(ibuf.p, IDX, sizeof(IDX));
    Buf inst = mkBuf(dev, phys, (size_t)N * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> pos(-0.92f, 0.92f);
    // escala en NDC: 0.02-0.07 → 7-25 px a 720 de ancho. Objetos más
    // pequeños que el desplazamiento por frame destruyen el PSNR del lerp
    // (sin motion vectors solo se mide el peor caso).
    std::uniform_real_distribution<float> esc(0.02f, 0.07f);
    float* ip = (float*)inst.p;
    for (int i = 0; i < N; i++) {
        ip[i*4] = pos(rng); ip[i*4+1] = pos(rng);
        ip[i*4+2] = 0.0f;   ip[i*4+3] = esc(rng);
    }
    size_t imgSz = (size_t)W * H * 4;
    Buf staging = mkBuf(dev, phys, imgSz * 4,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT);

    // ---- shaders ----
    auto mod = [&](const char* p) {
        auto code = readSpv(p);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VkShaderModule sm;
        if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS)
            die("vkCreateShaderModule");
        return sm;
    };
    VkShaderModule svScene = mod("fg_scene.vert.spv");
    VkShaderModule sfScene = mod("inst.frag.spv");
    VkShaderModule svLerp  = mod("fg_lerp.vert.spv");
    VkShaderModule sfLerp  = mod("fg_lerp.frag.spv");

    // ---- layouts: escena (SSBO + push float t) / lerp (2 input attachments) ----
    VkDescriptorSetLayoutBinding bScene{};
    bScene.binding = 0; bScene.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bScene.descriptorCount = 1; bScene.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 1; dslci.pBindings = &bScene;
    VkDescriptorSetLayout dslScene;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dslScene);
    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 2 * sizeof(float)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1; plci.pSetLayouts = &dslScene;
    plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
    VkPipelineLayout plScene;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &plScene) != VK_SUCCESS) die("plScene");

    VkDescriptorSetLayoutBinding bLerp[2] = {
        {0, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci2.bindingCount = 2; dslci2.pBindings = bLerp;
    VkDescriptorSetLayout dslLerp;
    vkCreateDescriptorSetLayout(dev, &dslci2, nullptr, &dslLerp);
    VkPipelineLayoutCreateInfo plci2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci2.setLayoutCount = 1; plci2.pSetLayouts = &dslLerp;
    VkPipelineLayout plLerp;
    if (vkCreatePipelineLayout(dev, &plci2, nullptr, &plLerp) != VK_SUCCESS) die("plLerp");

    // ---- pipelines ----
    auto mkStage = [](VkShaderStageFlagBits st, VkShaderModule m) {
        VkPipelineShaderStageCreateInfo s{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        s.stage = st; s.module = m; s.pName = "main";
        return s;
    };
    VkPipelineShaderStageCreateInfo stagesScene[2] = {
        mkStage(VK_SHADER_STAGE_VERTEX_BIT, svScene),
        mkStage(VK_SHADER_STAGE_FRAGMENT_BIT, sfScene),
    };
    VkPipelineShaderStageCreateInfo stagesLerp[2] = {
        mkStage(VK_SHADER_STAGE_VERTEX_BIT, svLerp),
        mkStage(VK_SHADER_STAGE_FRAGMENT_BIT, sfLerp),
    };
    VkVertexInputBindingDescription vbind{0, 24, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattr[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
    };
    VkPipelineVertexInputStateCreateInfo vvis{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vvis.vertexBindingDescriptionCount = 1; vvis.pVertexBindingDescriptions = &vbind;
    vvis.vertexAttributeDescriptionCount = 2; vvis.pVertexAttributeDescriptions = vattr;
    VkPipelineVertexInputStateCreateInfo vvisNone{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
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

    auto mkPipe = [&](VkPipelineShaderStageCreateInfo* st, VkPipelineVertexInputStateCreateInfo* vi,
                      VkPipelineLayout lay, VkRenderPass rp) {
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = st;
        gpci.pVertexInputState = vi;
        gpci.pInputAssemblyState = &ias;
        gpci.pViewportState = &vps;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pColorBlendState = &cbs;
        gpci.pDynamicState = &dys;
        gpci.layout = lay; gpci.renderPass = rp; gpci.subpass = 0;
        VkPipeline p;
        if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &p)
            != VK_SUCCESS) die("vkCreateGraphicsPipelines");
        return p;
    };
    VkPipeline pipeScene = mkPipe(stagesScene, &vvis, plScene, rpScene);
    VkPipeline pipeLerp  = mkPipe(stagesLerp, &vvisNone, plLerp, rpLerp);

    // ---- descriptors ----
    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 2},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 2; dpci.poolSizeCount = 2; dpci.pPoolSizes = dps;
    VkDescriptorPool dpool;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);
    VkDescriptorSet dsetScene, dsetLerp;
    {
        VkDescriptorSetAllocateInfo a{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        a.descriptorPool = dpool; a.descriptorSetCount = 1; a.pSetLayouts = &dslScene;
        vkAllocateDescriptorSets(dev, &a, &dsetScene);
        a.pSetLayouts = &dslLerp;
        vkAllocateDescriptorSets(dev, &a, &dsetLerp);
    }
    {
        VkDescriptorBufferInfo bi{inst.b, 0, (size_t)N * 16};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dsetScene; w.dstBinding = 0; w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
    {
        VkDescriptorImageInfo ii[2] = {
            {nullptr, imgA.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {nullptr, imgB.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = dsetLerp; w.descriptorCount = 2;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT; w.pImageInfo = ii;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }

    // ---- command pool + queries ----
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool;
    vkCreateCommandPool(dev, &cpci, nullptr, &cpool);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 6;
    VkQueryPool qpool;
    vkCreateQueryPool(dev, &qpci, nullptr, &qpool);

    // ---- fases separadas: 1 submit + waitIdle por fase ----
    // Motivo: en este driver los timestamps dentro de un único command buffer
    // no delimitan bien las fases (se colapsaba una fase a ~0.03 ms imposible).
    // Con submit por fase, wall = submit→waitIdle es inequívoco, y cada fase
    // tiene warmup propio que absorbe el coste de despertar (~17 ms 1er submit).
    VkViewport vp{0, 0, (float)W, (float)H, 0, 1};
    VkRect2D sc{{0, 0}, {W, H}};
    VkClearValue clr{{{0.04f, 0.05f, 0.09f, 1.f}}};
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = rpScene;
    rpbi.renderArea = {{0, 0}, {W, H}};
    rpbi.clearValueCount = 1; rpbi.pClearValues = &clr;

    auto beginPh = [&]() {
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bb.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bb);
        vkCmdResetQueryPool(cmd, qpool, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
    };
    auto endPh = [&]() {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool, 1);
        vkEndCommandBuffer(cmd);
    };
    auto scene = [&](VkFramebuffer fb, float t) {
        rpbi.framebuffer = fb;
        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeScene);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plScene,
                                0, 1, &dsetScene, 0, nullptr);
        float pcv[2] = {t, amp};
        vkCmdPushConstants(cmd, plScene, VK_SHADER_STAGE_VERTEX_BIT, 0,
                           sizeof(pcv), pcv);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf.b, &off);
        vkCmdBindIndexBuffer(cmd, ibuf.b, 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(cmd, NIDX, (uint32_t)N, 0, 0, 0);
        vkCmdEndRenderPass(cmd);
    };

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    auto submitWait = [&]() {
        vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);
    };

    struct Phase { double gpu, wall; };
    // rec: lambda que graba la fase completa en cmd (beginPh…endPh)
    auto runPhase = [&](auto&& rec) -> Phase {
        rec(); submitWait();                       // warmup (absorbe wake-up)
        rec();
        double t0 = now_ms();
        submitWait();
        double wall = now_ms() - t0;
        uint64_t raw[2] = {0, 0};
        vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(raw), raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        double gpu = (double)(raw[1] - raw[0]) * props.limits.timestampPeriod / 1e6;
        return {gpu, wall};
    };

    Phase phA = runPhase([&]{ beginPh(); scene(fbA, 0.0f);   endPh(); });
    Phase phB = runPhase([&]{ beginPh(); scene(fbB, 1.0f);   endPh(); });
    Phase phM = runPhase([&]{ beginPh(); scene(fbMid, 0.5f); endPh(); });

    // lerp A,B → FG (input attachments)
    Phase phL = runPhase([&]{
        beginPh();
        VkClearValue clrL{{{0, 0, 0, 1}}};
        VkRenderPassBeginInfo rpbi2{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rpbi2.renderPass = rpLerp; rpbi2.framebuffer = fbLerp;
        rpbi2.renderArea = {{0, 0}, {W, H}};
        rpbi2.clearValueCount = 1; rpbi2.pClearValues = &clrL;
        vkCmdBeginRenderPass(cmd, &rpbi2, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLerp);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, plLerp,
                                0, 1, &dsetLerp, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        endPh();
    });

    // readback: transición→TRANSFER_SRC, copia de las 4 imágenes, y vuelta
    // a SHADER_READ_ONLY para que la fase sea repetible (warmup + timed)
    Img* imgs[4] = {&imgA, &imgB, &imgMid, &imgFG};
    auto copyPhase = [&]{
        beginPh();
        VkImageMemoryBarrier imb[4];
        auto fillBarriers = [&](VkImageLayout from, VkImageLayout to,
                                VkAccessFlags srcA, VkAccessFlags dstA) {
            for (int i = 0; i < 4; i++) {
                imb[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                imb[i].srcAccessMask = srcA;
                imb[i].dstAccessMask = dstA;
                imb[i].oldLayout = from;
                imb[i].newLayout = to;
                imb[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb[i].image = imgs[i]->img;
                imb[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
        };
        fillBarriers(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 0, nullptr, 4, imb);
        for (int i = 0; i < 4; i++) {
            VkBufferImageCopy cpy{};
            cpy.bufferOffset = (size_t)imgSz * i;
            cpy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cpy.imageExtent = {W, H, 1};
            vkCmdCopyImageToBuffer(cmd, imgs[i]->img,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   staging.b, 1, &cpy);
        }
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        fillBarriers(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_TRANSFER_READ_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                             0, nullptr, 0, nullptr, 4, imb);
        endPh();
    };
    Phase phC = runPhase(copyPhase);

    double dA = phA.gpu, dB = phB.gpu, dMid = phM.gpu;
    double dLerp = phL.gpu, dCopy = phC.gpu;
    double wA = phA.wall, wB = phB.wall, wM = phM.wall;
    double wL = phL.wall, wC = phC.wall;
    double wall = wA + wB + wM + wL + wC;

    // ---- calidad: PSNR(FG vs MID) y baseline PSNR(A vs MID) ----
    const unsigned char* A    = (const unsigned char*)staging.p;
    const unsigned char* B    = A + imgSz;
    const unsigned char* MID  = A + imgSz * 2;
    const unsigned char* FG   = A + imgSz * 3;
    double seLerp = 0, seRep = 0, seNext = 0;
    size_t np = (size_t)W * H * 3;
    for (size_t i = 0; i < imgSz; i += 4)
        for (int c = 0; c < 3; c++) {
            double f = FG[i+c], m = MID[i+c], a = A[i+c], b = B[i+c];
            seLerp += (f-m)*(f-m);
            seRep  += (a-m)*(a-m);
            seNext += (b-m)*(b-m);
        }
    auto psnr = [&](double se) {
        double mse = se / np;
        return mse <= 1e-12 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse);
    };

    printf("\nframegen %ux%u, %d instancias, amp=%.2f NDC\n", W, H, N, amp);
    printf("%-24s %10s %10s\n", "fase", "GPU(ms)", "wall(ms)");
    printf("%-24s %10.3f %10.3f\n", "render A (t=0)", dA, wA);
    printf("%-24s %10.3f %10.3f\n", "render B (t=1)", dB, wB);
    printf("%-24s %10.3f %10.3f   <- referencia real\n", "render Mid (t=0.5)", dMid, wM);
    printf("%-24s %10.3f %10.3f   <- coste frame-gen\n", "interpolacion lerp", dLerp, wL);
    printf("%-24s %10.3f %10.3f\n", "readback 4 imagenes", dCopy, wC);
    printf("%-24s %10s %10.3f\n", "TOTAL", "-", wall);
    printf("\ncalidad del frame generado vs render real (t=0.5):\n");
    printf("  PSNR lerp(A,B)     : %6.2f dB\n", psnr(seLerp));
    printf("  PSNR repetir A     : %6.2f dB   (sin frame-gen)\n", psnr(seRep));
    printf("  PSNR usar B        : %6.2f dB   (adelantar frame)\n", psnr(seNext));
    printf("\nahorro: render real / lerp = %.1fx GPU, %.1fx wall  (+%.3f ms/frame)\n",
           dMid / dLerp, wM / wL, dMid - dLerp);

    // guardar FG y MID en PPM para inspección (RGBA→RGB, no leer W*3
    // consecutivos de un buffer W*4: desalinea canales y produce franjas)
    auto savePPM = [&](const char* path, const unsigned char* px) {
        FILE* f = fopen(path, "wb");
        if (!f) return;
        fprintf(f, "P6\n%u %u\n255\n", W, H);
        std::vector<unsigned char> row((size_t)W * 3);
        for (uint32_t y = H; y-- > 0;) {
            const unsigned char* s = px + (size_t)y * W * 4;
            for (uint32_t x = 0; x < W; x++) {
                row[x*3]   = s[x*4];
                row[x*3+1] = s[x*4+1];
                row[x*3+2] = s[x*4+2];
            }
            fwrite(row.data(), 1, row.size(), f);
        }
        fclose(f);
    };
    savePPM("fg_mid.ppm", MID);
    savePPM("fg_gen.ppm", FG);

    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyCommandPool(dev, cpool, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipeline(dev, pipeScene, nullptr);
    vkDestroyPipeline(dev, pipeLerp, nullptr);
    vkDestroyPipelineLayout(dev, plScene, nullptr);
    vkDestroyPipelineLayout(dev, plLerp, nullptr);
    vkDestroyDescriptorSetLayout(dev, dslScene, nullptr);
    vkDestroyDescriptorSetLayout(dev, dslLerp, nullptr);
    vkDestroyShaderModule(dev, svScene, nullptr);
    vkDestroyShaderModule(dev, sfScene, nullptr);
    vkDestroyShaderModule(dev, svLerp, nullptr);
    vkDestroyShaderModule(dev, sfLerp, nullptr);
    vkDestroyFramebuffer(dev, fbA, nullptr);
    vkDestroyFramebuffer(dev, fbB, nullptr);
    vkDestroyFramebuffer(dev, fbMid, nullptr);
    vkDestroyFramebuffer(dev, fbLerp, nullptr);
    vkDestroyRenderPass(dev, rpScene, nullptr);
    vkDestroyRenderPass(dev, rpLerp, nullptr);
    for (Img* I : {&imgA, &imgB, &imgMid, &imgFG}) {
        vkDestroyImageView(dev, I->view, nullptr);
        vkDestroyImage(dev, I->img, nullptr);
        vkFreeMemory(dev, I->mem, nullptr);
    }
    for (Buf* g : {&vbuf, &ibuf, &inst, &staging}) {
        vkUnmapMemory(dev, g->m);
        vkDestroyBuffer(dev, g->b, nullptr);
        vkFreeMemory(dev, g->m, nullptr);
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return 0;
}
