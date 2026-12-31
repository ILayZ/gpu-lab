#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SIZE 64
#define BYTES (SIZE * SIZE * 4)
#define VK_OK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { fprintf(stderr, "%s: %d\n", #call, result); goto done; } } while (0)

static void json_string(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') printf("\\%c", *p);
        else if (*p < 32 || *p >= 127) printf("\\u%04x", (unsigned)*p);
        else putchar(*p);
    }
    putchar('"');
}
static int sw(const char *s) {
    return strstr(s,"llvmpipe") || strstr(s,"lavapipe") || strstr(s,"softpipe") ||
           strstr(s,"SwiftShader") || strstr(s,"software") || strstr(s,"Software");
}
static int uuid_nonzero(const uint8_t uuid[VK_UUID_SIZE]) {
    for (unsigned i=0;i<VK_UUID_SIZE;++i) if(uuid[i]) return 1;
    return 0;
}
static void json_uuid(const uint8_t uuid[VK_UUID_SIZE]) {
    if(!uuid_nonzero(uuid)) {printf("null");return;}
    putchar('"');
    for(unsigned i=0;i<VK_UUID_SIZE;++i) printf("%02x",(unsigned)uuid[i]);
    putchar('"');
}
static uint32_t mem_type(VkPhysicalDevice p, uint32_t mask, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(p,&mp);
    for (uint32_t i=0;i<mp.memoryTypeCount;++i)
        if ((mask & (1u<<i)) && (mp.memoryTypes[i].propertyFlags & flags)==flags) return i;
    return UINT32_MAX;
}
static VkShaderModule shader(VkDevice d,const char *path) {
    FILE *f=fopen(path,"rb"); if (!f) return VK_NULL_HANDLE;
    uint32_t data[8192];
    size_t n=fread(data,1,sizeof(data),f);
    int ok=feof(f) && n>0 && n%4==0;
    fclose(f);
    VkShaderModule m=VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci={.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,.codeSize=n,.pCode=data};
    if (!ok || vkCreateShaderModule(d,&ci,NULL,&m)!=VK_SUCCESS) return VK_NULL_HANDLE;
    return m;
}
static int write_pixels(const uint8_t *p) {
    FILE *f=fopen("vulkan.ppm","wb"); if (!f) return 0;
    int ok=fprintf(f,"P6\n64 64\n255\n")>0;
    for (unsigned i=0;i<SIZE*SIZE && ok;++i) ok=fwrite(p+i*4,1,3,f)==3;
    return fclose(f)==0 && ok;
}
int main(int argc,char **argv) {
    if (argc!=4 || (strcmp(argv[1],"hardware") && strcmp(argv[1],"software_ci"))) return 2;
    int ci=!strcmp(argv[1],"software_ci"), rc=2;
    setvbuf(stdout,NULL,_IONBF,0);
    VkInstance instance=VK_NULL_HANDLE;
    VkPhysicalDevice ps[64], p=VK_NULL_HANDLE;
    VkDevice d=VK_NULL_HANDLE;
    VkImage image=VK_NULL_HANDLE; VkDeviceMemory imem=VK_NULL_HANDLE,bmem=VK_NULL_HANDLE;
    VkImageView view=VK_NULL_HANDLE; VkBuffer buffer=VK_NULL_HANDLE;
    VkRenderPass pass=VK_NULL_HANDLE; VkFramebuffer fb=VK_NULL_HANDLE;
    VkShaderModule vert=VK_NULL_HANDLE,frag=VK_NULL_HANDLE;
    VkPipelineLayout layout=VK_NULL_HANDLE; VkPipeline pipeline=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE; VkFence fence=VK_NULL_HANDLE;
    int mapped=0; void *pixels=NULL;
    const char *reason="instance";
    VkApplicationInfo app={.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,.pApplicationName="GPU Lab original triangle",.apiVersion=VK_API_VERSION_1_1};
    VkInstanceCreateInfo ici={.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,.pApplicationInfo=&app};
    VK_OK(vkCreateInstance(&ici,NULL,&instance));
    printf("{\"event\":\"instance\"}\n");
    reason="physical_device";
    uint32_t n=0, matched=0, missing_uuid=0;
    VK_OK(vkEnumeratePhysicalDevices(instance,&n,NULL));
    if(n>64) {
        printf("{\"event\":\"enumeration\",\"reported_count\":%u,\"error\":\"device_limit_exceeded\"}\n",n);
        goto done;
    }
    if(n) VK_OK(vkEnumeratePhysicalDevices(instance,&n,ps));
    VkPhysicalDeviceProperties props={0};
    uint8_t matched_uuids[64][VK_UUID_SIZE]={{0}};
    printf("{\"event\":\"enumeration\",\"devices\":[");
    for(uint32_t i=0;i<n;++i) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(ps[i],&pr);
        VkPhysicalDeviceIDProperties id={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        if(pr.apiVersion>=VK_API_VERSION_1_1) {
            VkPhysicalDeviceProperties2 pr2={.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,.pNext=&id};
            vkGetPhysicalDeviceProperties2(ps[i],&pr2);
        }
        int valid=ci ? pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU && sw(pr.deviceName) :
            pr.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && pr.vendorID==0x10de && !sw(pr.deviceName);
        if(i) putchar(',');
        printf("{\"name\":");json_string(pr.deviceName);
        printf(",\"vendor_id\":%u,\"device_type\":%u,\"device_uuid\":",pr.vendorID,pr.deviceType);
        json_uuid(id.deviceUUID);
        printf(",\"eligible\":%s}",valid?"true":"false");
        if(!valid) continue;
        if(!uuid_nonzero(id.deviceUUID)) {++missing_uuid;continue;}
        int duplicate=0;
        for(uint32_t j=0;j<matched;++j)
            if(!memcmp(matched_uuids[j],id.deviceUUID,VK_UUID_SIZE)) {duplicate=1;break;}
        if(!duplicate) {
            memcpy(matched_uuids[matched],id.deviceUUID,VK_UUID_SIZE);
            ++matched;
            if(matched==1){p=ps[i];props=pr;}
        }
    }
    printf("],\"matched\":%u,\"missing_uuid\":%u}\n",matched,missing_uuid);
    if(matched!=1 || missing_uuid) goto done;
    printf("{\"event\":\"device\",\"vulkan_device\":");json_string(props.deviceName);
    printf(",\"vulkan_vendor_id\":%u,\"vulkan_device_type\":%u,\"driver_version_raw\":%u,\"api_version_raw\":%u,\"device_uuid\":",
        props.vendorID,props.deviceType,props.driverVersion,props.apiVersion);
    json_uuid(matched_uuids[0]);printf("}\n");
    reason="graphics_queue"; uint32_t qn=0,qf=UINT32_MAX;
    VkQueueFamilyProperties qs[256]; vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,NULL);
    if(!qn || qn>256) goto done;
    vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,qs);
    for(uint32_t i=0;i<qn;++i) if(qs[i].queueCount && (qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)){qf=i;break;}
    if(qf==UINT32_MAX) goto done;
    float priority=1.0f;
    VkDeviceQueueCreateInfo qci={.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex=qf,.queueCount=1,.pQueuePriorities=&priority};
    VkDeviceCreateInfo dci={.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,.queueCreateInfoCount=1,.pQueueCreateInfos=&qci};
    VK_OK(vkCreateDevice(p,&dci,NULL,&d));
    VkQueue queue;vkGetDeviceQueue(d,qf,0,&queue);
    printf("{\"event\":\"queue\",\"family\":%u,\"flags\":%u}\n",qf,qs[qf].queueFlags);
    reason="offscreen_resources";
    VkImageCreateInfo image_ci={.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,
        .format=VK_FORMAT_R8G8B8A8_UNORM,.extent={SIZE,SIZE,1},.mipLevels=1,.arrayLayers=1,
        .samples=VK_SAMPLE_COUNT_1_BIT,.tiling=VK_IMAGE_TILING_OPTIMAL,
        .usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode=VK_SHARING_MODE_EXCLUSIVE,.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED};
    VK_OK(vkCreateImage(d,&image_ci,NULL,&image));
    VkMemoryRequirements req;vkGetImageMemoryRequirements(d,image,&req);
    uint32_t mt=mem_type(p,req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if(mt==UINT32_MAX) goto done;
    VkMemoryAllocateInfo alloc={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=req.size,.memoryTypeIndex=mt};
    VK_OK(vkAllocateMemory(d,&alloc,NULL,&imem));VK_OK(vkBindImageMemory(d,image,imem,0));
    VkImageViewCreateInfo vci={.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=image,.viewType=VK_IMAGE_VIEW_TYPE_2D,
        .format=image_ci.format,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    VK_OK(vkCreateImageView(d,&vci,NULL,&view));
    VkBufferCreateInfo bci={.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=BYTES,.usage=VK_BUFFER_USAGE_TRANSFER_DST_BIT,.sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VK_OK(vkCreateBuffer(d,&bci,NULL,&buffer));vkGetBufferMemoryRequirements(d,buffer,&req);
    mt=mem_type(p,req.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if(mt==UINT32_MAX) goto done;
    alloc.allocationSize=req.size;alloc.memoryTypeIndex=mt;
    VK_OK(vkAllocateMemory(d,&alloc,NULL,&bmem));VK_OK(vkBindBufferMemory(d,buffer,bmem,0));
    printf("{\"event\":\"resources\",\"width\":64,\"height\":64}\n");
    reason="pipeline";
    VkAttachmentDescription ad={.format=image_ci.format,.samples=VK_SAMPLE_COUNT_1_BIT,.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp=VK_ATTACHMENT_STORE_OP_STORE,.stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE,.stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout=VK_IMAGE_LAYOUT_UNDEFINED,.finalLayout=VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    VkAttachmentReference ar={.attachment=0,.layout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub={.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS,.colorAttachmentCount=1,.pColorAttachments=&ar};
    VkSubpassDependency dep={.srcSubpass=0,.dstSubpass=VK_SUBPASS_EXTERNAL,.srcStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask=VK_PIPELINE_STAGE_TRANSFER_BIT,.srcAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT};
    VkRenderPassCreateInfo rp={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,.attachmentCount=1,.pAttachments=&ad,
        .subpassCount=1,.pSubpasses=&sub,.dependencyCount=1,.pDependencies=&dep};
    VK_OK(vkCreateRenderPass(d,&rp,NULL,&pass));
    VkFramebufferCreateInfo fci={.sType=VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,.renderPass=pass,.attachmentCount=1,.pAttachments=&view,
        .width=SIZE,.height=SIZE,.layers=1};
    VK_OK(vkCreateFramebuffer(d,&fci,NULL,&fb));
    vert=shader(d,argv[2]);frag=shader(d,argv[3]);if(!vert || !frag) goto done;
    VkPipelineShaderStageCreateInfo stages[]={
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_VERTEX_BIT,.module=vert,.pName="main"},
        {.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_FRAGMENT_BIT,.module=frag,.pName="main"}};
    VkPipelineVertexInputStateCreateInfo vi={.sType=VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia={.sType=VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport vp={.width=SIZE,.height=SIZE,.maxDepth=1};
    VkRect2D rect={{0,0},{SIZE,SIZE}};
    VkPipelineViewportStateCreateInfo vs={.sType=VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,.viewportCount=1,.pViewports=&vp,.scissorCount=1,.pScissors=&rect};
    VkPipelineRasterizationStateCreateInfo rs={.sType=VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,.polygonMode=VK_POLYGON_MODE_FILL,
        .cullMode=VK_CULL_MODE_NONE,.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE,.lineWidth=1};
    VkPipelineMultisampleStateCreateInfo ms={.sType=VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState cba={.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT};
    VkPipelineColorBlendStateCreateInfo cb={.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,.attachmentCount=1,.pAttachments=&cba};
    VkPipelineLayoutCreateInfo lci={.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    VK_OK(vkCreatePipelineLayout(d,&lci,NULL,&layout));
    VkGraphicsPipelineCreateInfo gp={.sType=VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,.stageCount=2,.pStages=stages,
        .pVertexInputState=&vi,.pInputAssemblyState=&ia,.pViewportState=&vs,.pRasterizationState=&rs,.pMultisampleState=&ms,
        .pColorBlendState=&cb,.layout=layout,.renderPass=pass,.subpass=0};
    VK_OK(vkCreateGraphicsPipelines(d,VK_NULL_HANDLE,1,&gp,NULL,&pipeline));
    printf("{\"event\":\"pipeline\"}\n");
    reason="draw_and_readback";
    VkCommandPoolCreateInfo pci={.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,.queueFamilyIndex=qf};
    VK_OK(vkCreateCommandPool(d,&pci,NULL,&pool));
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo cai={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,.commandPool=pool,.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY,.commandBufferCount=1};
    VK_OK(vkAllocateCommandBuffers(d,&cai,&cmd));
    VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_OK(vkBeginCommandBuffer(cmd,&begin));
    VkClearValue clear={.color={{0,0,0,1}}};
    VkRenderPassBeginInfo rb={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,.renderPass=pass,.framebuffer=fb,.renderArea=rect,.clearValueCount=1,.pClearValues=&clear};
    vkCmdBeginRenderPass(cmd,&rb,VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);vkCmdDraw(cmd,3,1,0,0);vkCmdEndRenderPass(cmd);
    VkBufferImageCopy copy={.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={SIZE,SIZE,1}};
    vkCmdCopyImageToBuffer(cmd,image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,buffer,1,&copy);
    VkBufferMemoryBarrier barrier={.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask=VK_ACCESS_HOST_READ_BIT,.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
        .buffer=buffer,.size=VK_WHOLE_SIZE};
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,NULL,1,&barrier,0,NULL);
    VK_OK(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fc={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VK_OK(vkCreateFence(d,&fc,NULL,&fence));
    VkSubmitInfo submit={.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO,.commandBufferCount=1,.pCommandBuffers=&cmd};
    VK_OK(vkQueueSubmit(queue,1,&submit,fence));VK_OK(vkWaitForFences(d,1,&fence,VK_TRUE,2000000000ULL));
    printf("{\"event\":\"draw_submitted\",\"vertices\":3,\"fence_complete\":true}\n");
    VK_OK(vkMapMemory(d,bmem,0,BYTES,0,&pixels));mapped=1;
    if(!write_pixels(pixels))goto done;
    const uint8_t *px=pixels,*center=px+(SIZE/2*SIZE+SIZE/2)*4,*corner=px+(SIZE+1)*4;
    if(center[0]<180 || center[1]>90 || center[2]>90 || corner[0]>20 || corner[1]>20 || corner[2]>20) goto done;
    printf("{\"event\":\"pixels_verified\"}\n");rc=0;
done:
    if(rc) {printf("{\"event\":\"failure\",\"stage\":");json_string(reason);printf("}\n");}
    if(d){
        vkDeviceWaitIdle(d);
        if(mapped)vkUnmapMemory(d,bmem);
        if(fence)vkDestroyFence(d,fence,NULL);
        if(pool)vkDestroyCommandPool(d,pool,NULL);
        if(pipeline)vkDestroyPipeline(d,pipeline,NULL);
        if(layout)vkDestroyPipelineLayout(d,layout,NULL);
        if(vert)vkDestroyShaderModule(d,vert,NULL);
        if(frag)vkDestroyShaderModule(d,frag,NULL);
        if(fb)vkDestroyFramebuffer(d,fb,NULL);
        if(pass)vkDestroyRenderPass(d,pass,NULL);
        if(buffer)vkDestroyBuffer(d,buffer,NULL);
        if(bmem)vkFreeMemory(d,bmem,NULL);
        if(view)vkDestroyImageView(d,view,NULL);
        if(image)vkDestroyImage(d,image,NULL);
        if(imem)vkFreeMemory(d,imem,NULL);
        vkDestroyDevice(d,NULL);
    }
    if(instance)vkDestroyInstance(instance,NULL);
    return rc;
}
