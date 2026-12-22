// A Vulkan layer that writes down every call made through it, for comparing two builds of the
// NeuralScale layer. It goes underneath (VK_INSTANCE_LAYERS=<neuralscale>:VK_LAYER_TEST_record)
// and writes to $RECORD_FILE. Handles are written as numbers in order of appearance and memory
// addresses are left out, so two runs that do the same thing give the same file.
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#define EXPORT __attribute__((visibility("default")))
#define COUNT(a) (sizeof(a) / sizeof *(a))

typedef struct Link { struct Link *next; PFN_vkGetInstanceProcAddr gipa; void *gdpa; } Link;
typedef struct Chain { VkStructureType sType; const void *pNext; int function; Link *link; } Chain;
static PFN_vkGetInstanceProcAddr next_gipa; static PFN_vkGetDeviceProcAddr next_gdpa; static VkInstance instance;
static FILE *out; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct { uint64_t h; int id; char k; } ids[65536]; static int nids, counts[128];

static void w(const char *f, ...) { va_list a; if (!out) return; va_start(a, f); vfprintf(out, f, a); va_end(a); }
static int fresh(char k, uint64_t h) { if (nids < (int)COUNT(ids)) { ids[nids].h = h; ids[nids].k = k; ids[nids].id = ++counts[(int)k]; nids++; } return counts[(int)k]; }
static int id(char k, uint64_t h) { if (!h) return 0; for (int i = nids; i--;) if (ids[i].h == h && ids[i].k == k) return ids[i].id; return fresh(k, h); }
static void hex(const void *p, size_t n) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) w("%02x", b[i]); }
// Shader parameters can hold GPU addresses, which change from run to run: written as buffer+offset.
static struct { uint64_t at, size; int buf; } addr[256]; static int naddr;
static struct { uint64_t h, size; } bufs[4096]; static int nbufs;
static void hexaddr(const void *p, size_t n) {
  const uint8_t *b = p;
  for (size_t i = 0; i < n;) {
    uint64_t v = 0; int hit = 0;
    if (i % 8 == 0 && i + 8 <= n) { memcpy(&v, b + i, 8); for (int k = naddr; k-- && !hit;) if (v >= addr[k].at && v < addr[k].at + addr[k].size) { w("<b%d+%llu>", addr[k].buf, (unsigned long long)(v - addr[k].at)); hit = 1; } }
    if (hit) i += 8; else w("%02x", b[i++]);
  }
}
static uint32_t sum(const void *p, size_t n) { const uint8_t *b = p; uint32_t h = 2166136261u; while (n--) h = (h ^ *b++) * 16777619u; return h; }
#define ID(k, h) id(k, (uint64_t)(h))
#define NEW(k, h) fresh(k, (uint64_t)(h))
#define BEGIN pthread_mutex_lock(&mu)
#define END w("\n"); pthread_mutex_unlock(&mu)
#define N(fn) static PFN_##fn next_##fn; static VKAPI_ATTR

static void chain(const VkBaseInStructure *p) { for (; p; p = p->pNext) w(" +%d", p->sType); }

N(vkCreateBuffer) VkResult VKAPI_CALL r_vkCreateBuffer(VkDevice d, const VkBufferCreateInfo *c, const VkAllocationCallbacks *a, VkBuffer *o) { VkResult r = next_vkCreateBuffer(d, c, a, o); BEGIN; if (nbufs < (int)COUNT(bufs)) { bufs[nbufs].h = (uint64_t)*o; bufs[nbufs++].size = c->size; } w("CreateBuffer b%d size %llu usage %x flags %x", NEW('b', *o), (unsigned long long)c->size, c->usage, c->flags); chain(c->pNext); END; return r; }
N(vkCreateImage) VkResult VKAPI_CALL r_vkCreateImage(VkDevice d, const VkImageCreateInfo *c, const VkAllocationCallbacks *a, VkImage *o) { VkResult r = next_vkCreateImage(d, c, a, o); BEGIN; w("CreateImage i%d type %d fmt %d %ux%ux%u mips %u layers %u tiling %d usage %x flags %x layout %d", NEW('i', *o), c->imageType, c->format, c->extent.width, c->extent.height, c->extent.depth, c->mipLevels, c->arrayLayers, c->tiling, c->usage, c->flags, c->initialLayout); chain(c->pNext); END; return r; }
N(vkCreateImageView) VkResult VKAPI_CALL r_vkCreateImageView(VkDevice d, const VkImageViewCreateInfo *c, const VkAllocationCallbacks *a, VkImageView *o) { VkResult r = next_vkCreateImageView(d, c, a, o); BEGIN; w("CreateImageView v%d of i%d type %d fmt %d swz ", NEW('v', *o), ID('i', c->image), c->viewType, c->format); hex(&c->components, sizeof c->components); w(" range "); hex(&c->subresourceRange, sizeof c->subresourceRange); chain(c->pNext); END; return r; }
N(vkCreateSampler) VkResult VKAPI_CALL r_vkCreateSampler(VkDevice d, const VkSamplerCreateInfo *c, const VkAllocationCallbacks *a, VkSampler *o) { VkResult r = next_vkCreateSampler(d, c, a, o); BEGIN; w("CreateSampler s%d ", NEW('s', *o)); hex(&c->flags, sizeof *c - offsetof(VkSamplerCreateInfo, flags)); END; return r; }
N(vkCreateShaderModule) VkResult VKAPI_CALL r_vkCreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *c, const VkAllocationCallbacks *a, VkShaderModule *o) { VkResult r = next_vkCreateShaderModule(d, c, a, o); BEGIN; w("CreateShaderModule m%d size %zu sum %08x", NEW('m', *o), c->codeSize, sum(c->pCode, c->codeSize)); END; return r; }
N(vkCreateDescriptorSetLayout) VkResult VKAPI_CALL r_vkCreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo *c, const VkAllocationCallbacks *a, VkDescriptorSetLayout *o) { VkResult r = next_vkCreateDescriptorSetLayout(d, c, a, o); BEGIN; w("CreateDescriptorSetLayout l%d flags %x", NEW('l', *o), c->flags); for (uint32_t i = 0; i < c->bindingCount; i++) { const VkDescriptorSetLayoutBinding *b = &c->pBindings[i]; w(" [%u type %d x%u stages %x imm", b->binding, b->descriptorType, b->descriptorCount, b->stageFlags); if (b->pImmutableSamplers && (b->descriptorType == 0 || b->descriptorType == 1)) for (uint32_t k = 0; k < b->descriptorCount; k++) w(" s%d", ID('s', b->pImmutableSamplers[k])); w("]"); } chain(c->pNext); END; return r; }
N(vkCreatePipelineLayout) VkResult VKAPI_CALL r_vkCreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo *c, const VkAllocationCallbacks *a, VkPipelineLayout *o) { VkResult r = next_vkCreatePipelineLayout(d, c, a, o); BEGIN; w("CreatePipelineLayout p%d sets", NEW('p', *o)); for (uint32_t i = 0; i < c->setLayoutCount; i++) w(" l%d", ID('l', c->pSetLayouts[i])); w(" push "); hex(c->pPushConstantRanges, c->pushConstantRangeCount * sizeof(VkPushConstantRange)); END; return r; }
N(vkCreateDescriptorPool) VkResult VKAPI_CALL r_vkCreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo *c, const VkAllocationCallbacks *a, VkDescriptorPool *o) { VkResult r = next_vkCreateDescriptorPool(d, c, a, o); BEGIN; w("CreateDescriptorPool o%d flags %x sets %u sizes ", NEW('o', *o), c->flags, c->maxSets); hex(c->pPoolSizes, c->poolSizeCount * sizeof(VkDescriptorPoolSize)); chain(c->pNext); END; return r; }
N(vkAllocateDescriptorSets) VkResult VKAPI_CALL r_vkAllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo *c, VkDescriptorSet *o) { VkResult r = next_vkAllocateDescriptorSets(d, c, o); BEGIN; w("AllocateDescriptorSets from o%d = %d", ID('o', c->descriptorPool), r); if (!r) for (uint32_t i = 0; i < c->descriptorSetCount; i++) w(" t%d:l%d", NEW('t', o[i]), ID('l', c->pSetLayouts[i])); END; return r; }
N(vkUpdateDescriptorSets) void VKAPI_CALL r_vkUpdateDescriptorSets(VkDevice d, uint32_t n, const VkWriteDescriptorSet *s, uint32_t cn, const VkCopyDescriptorSet *cs) {
  next_vkUpdateDescriptorSets(d, n, s, cn, cs); BEGIN; w("UpdateDescriptorSets copies %u", cn);
  for (uint32_t i = 0; i < n; i++) { w(" [t%d.%u+%u type %d", ID('t', s[i].dstSet), s[i].dstBinding, s[i].dstArrayElement, s[i].descriptorType);
    for (uint32_t k = 0; k < s[i].descriptorCount; k++) { int t = s[i].descriptorType;
      if (t == 0) w(" s%d", ID('s', s[i].pImageInfo[k].sampler)); else if (t == 1) w(" s%d v%d @%d", ID('s', s[i].pImageInfo[k].sampler), ID('v', s[i].pImageInfo[k].imageView), s[i].pImageInfo[k].imageLayout);
      else if (t <= 3) w(" v%d @%d", ID('v', s[i].pImageInfo[k].imageView), s[i].pImageInfo[k].imageLayout); else if (t >= 6 && t <= 9) w(" b%d %llu+%llu", ID('b', s[i].pBufferInfo[k].buffer), (unsigned long long)s[i].pBufferInfo[k].offset, (unsigned long long)s[i].pBufferInfo[k].range); }
    w("]"); } END; }
N(vkCreateComputePipelines) VkResult VKAPI_CALL r_vkCreateComputePipelines(VkDevice d, VkPipelineCache pc, uint32_t n, const VkComputePipelineCreateInfo *c, const VkAllocationCallbacks *a, VkPipeline *o) {
  VkResult r = next_vkCreateComputePipelines(d, pc, n, c, a, o); BEGIN; for (uint32_t i = 0; i < n; i++) { w("CreateComputePipeline e%d = %d m%d %s p%d flags %x/%x", NEW('e', o[i]), r, ID('m', c[i].stage.module), c[i].stage.pName, ID('p', c[i].layout), c[i].flags, c[i].stage.flags);
    const VkSpecializationInfo *s = c[i].stage.pSpecializationInfo; if (s) { w(" spec "); hex(s->pMapEntries, s->mapEntryCount * sizeof *s->pMapEntries); w("/"); hex(s->pData, s->dataSize); }
    for (const VkBaseInStructure *x = c[i].stage.pNext; x; x = x->pNext) if (x->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) w(" subgroup %u", ((const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *)x)->requiredSubgroupSize); chain(c[i].stage.pNext); if (i + 1 < n) w("\n"); } END; return r; }
N(vkAllocateMemory) VkResult VKAPI_CALL r_vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *c, const VkAllocationCallbacks *a, VkDeviceMemory *o) { VkResult r = next_vkAllocateMemory(d, c, a, o); BEGIN; w("AllocateMemory y%d size %llu type %u", NEW('y', *o), (unsigned long long)c->allocationSize, c->memoryTypeIndex); chain(c->pNext); END; return r; }
N(vkBindBufferMemory) VkResult VKAPI_CALL r_vkBindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) { BEGIN; w("BindBufferMemory b%d y%d %llu", ID('b', b), ID('y', m), (unsigned long long)o); END; return next_vkBindBufferMemory(d, b, m, o); }
N(vkBindImageMemory) VkResult VKAPI_CALL r_vkBindImageMemory(VkDevice d, VkImage b, VkDeviceMemory m, VkDeviceSize o) { BEGIN; w("BindImageMemory i%d y%d %llu", ID('i', b), ID('y', m), (unsigned long long)o); END; return next_vkBindImageMemory(d, b, m, o); }
N(vkMapMemory) VkResult VKAPI_CALL r_vkMapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void **p) { BEGIN; w("MapMemory y%d %llu+%llu", ID('y', m), (unsigned long long)o, (unsigned long long)s); END; return next_vkMapMemory(d, m, o, s, f, p); }
N(vkUnmapMemory) void VKAPI_CALL r_vkUnmapMemory(VkDevice d, VkDeviceMemory m) { BEGIN; w("UnmapMemory y%d", ID('y', m)); END; next_vkUnmapMemory(d, m); }
#define DESTROY(fn, T, k) N(fn) void VKAPI_CALL r_##fn(VkDevice d, T h, const VkAllocationCallbacks *a) { BEGIN; w("%s %c%d", #fn, k, ID(k, h)); END; next_##fn(d, h, a); }
DESTROY(vkDestroyBuffer, VkBuffer, 'b') DESTROY(vkDestroyImage, VkImage, 'i') DESTROY(vkDestroyImageView, VkImageView, 'v') DESTROY(vkDestroySampler, VkSampler, 's') DESTROY(vkDestroyShaderModule, VkShaderModule, 'm') DESTROY(vkDestroyDescriptorSetLayout, VkDescriptorSetLayout, 'l')
DESTROY(vkDestroyPipelineLayout, VkPipelineLayout, 'p') DESTROY(vkDestroyDescriptorPool, VkDescriptorPool, 'o') DESTROY(vkDestroyPipeline, VkPipeline, 'e') DESTROY(vkFreeMemory, VkDeviceMemory, 'y') DESTROY(vkDestroyEvent, VkEvent, 'n') DESTROY(vkDestroyQueryPool, VkQueryPool, 'q') DESTROY(vkDestroyFence, VkFence, 'f')
N(vkCreateEvent) VkResult VKAPI_CALL r_vkCreateEvent(VkDevice d, const VkEventCreateInfo *c, const VkAllocationCallbacks *a, VkEvent *o) { VkResult r = next_vkCreateEvent(d, c, a, o); BEGIN; w("CreateEvent n%d flags %x", NEW('n', *o), c->flags); END; return r; }
N(vkSetEvent) VkResult VKAPI_CALL r_vkSetEvent(VkDevice d, VkEvent e) { BEGIN; w("SetEvent n%d", ID('n', e)); END; return next_vkSetEvent(d, e); }
N(vkResetEvent) VkResult VKAPI_CALL r_vkResetEvent(VkDevice d, VkEvent e) { BEGIN; w("ResetEvent n%d", ID('n', e)); END; return next_vkResetEvent(d, e); }
N(vkCreateQueryPool) VkResult VKAPI_CALL r_vkCreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo *c, const VkAllocationCallbacks *a, VkQueryPool *o) { VkResult r = next_vkCreateQueryPool(d, c, a, o); BEGIN; w("CreateQueryPool q%d type %d x%u", NEW('q', *o), c->queryType, c->queryCount); END; return r; }
N(vkCreateFence) VkResult VKAPI_CALL r_vkCreateFence(VkDevice d, const VkFenceCreateInfo *c, const VkAllocationCallbacks *a, VkFence *o) { VkResult r = next_vkCreateFence(d, c, a, o); BEGIN; w("CreateFence f%d flags %x", NEW('f', *o), c->flags); END; return r; }
N(vkGetQueryPoolResults) VkResult VKAPI_CALL r_vkGetQueryPoolResults(VkDevice d, VkQueryPool q, uint32_t f, uint32_t n, size_t s, void *p, VkDeviceSize st, VkQueryResultFlags fl) { BEGIN; w("GetQueryPoolResults q%d %u+%u size %zu stride %llu flags %x", ID('q', q), f, n, s, (unsigned long long)st, fl); END; return next_vkGetQueryPoolResults(d, q, f, n, s, p, st, fl); }
N(vkBeginCommandBuffer) VkResult VKAPI_CALL r_vkBeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo *b) { BEGIN; w("---- BeginCommandBuffer"); END; return next_vkBeginCommandBuffer(c, b); }
N(vkCmdBindPipeline) void VKAPI_CALL r_vkCmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint b, VkPipeline p) { BEGIN; w("CmdBindPipeline %d e%d", b, ID('e', p)); END; next_vkCmdBindPipeline(c, b, p); }
N(vkCmdBindDescriptorSets) void VKAPI_CALL r_vkCmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint b, VkPipelineLayout l, uint32_t f, uint32_t n, const VkDescriptorSet *s, uint32_t dn, const uint32_t *dy) { BEGIN; w("CmdBindDescriptorSets %d p%d from %u", b, ID('p', l), f); for (uint32_t i = 0; i < n; i++) w(" t%d", ID('t', s[i])); w(" dyn "); hex(dy, dn * 4); END; next_vkCmdBindDescriptorSets(c, b, l, f, n, s, dn, dy); }
N(vkCmdPushConstants) void VKAPI_CALL r_vkCmdPushConstants(VkCommandBuffer c, VkPipelineLayout l, VkShaderStageFlags s, uint32_t o, uint32_t n, const void *p) { BEGIN; w("CmdPushConstants p%d stages %x at %u ", ID('p', l), s, o); hexaddr(p, n); END; next_vkCmdPushConstants(c, l, s, o, n, p); }
N(vkCmdDispatch) void VKAPI_CALL r_vkCmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) { BEGIN; w("CmdDispatch %u %u %u", x, y, z); END; next_vkCmdDispatch(c, x, y, z); }
static void bars(uint32_t mn, const VkMemoryBarrier *m, uint32_t bn, const VkBufferMemoryBarrier *b, uint32_t in, const VkImageMemoryBarrier *i) {
  while (mn--) { w(" [mem %x>%x]", m->srcAccessMask, m->dstAccessMask); m++; }
  while (bn--) { w(" [b%d %x>%x q %x>%x %llu+%llu]", ID('b', b->buffer), b->srcAccessMask, b->dstAccessMask, b->srcQueueFamilyIndex, b->dstQueueFamilyIndex, (unsigned long long)b->offset, (unsigned long long)b->size); b++; }
  while (in--) { w(" [i%d %x>%x layout %d>%d q %x>%x ", ID('i', i->image), i->srcAccessMask, i->dstAccessMask, i->oldLayout, i->newLayout, i->srcQueueFamilyIndex, i->dstQueueFamilyIndex); hex(&i->subresourceRange, sizeof i->subresourceRange); w("]"); i++; } }
N(vkCmdPipelineBarrier) void VKAPI_CALL r_vkCmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags t, VkDependencyFlags f, uint32_t mn, const VkMemoryBarrier *m, uint32_t bn, const VkBufferMemoryBarrier *b, uint32_t in, const VkImageMemoryBarrier *i) { BEGIN; w("CmdPipelineBarrier %x>%x flags %x", s, t, f); bars(mn, m, bn, b, in, i); END; next_vkCmdPipelineBarrier(c, s, t, f, mn, m, bn, b, in, i); }
N(vkCmdWaitEvents) void VKAPI_CALL r_vkCmdWaitEvents(VkCommandBuffer c, uint32_t n, const VkEvent *e, VkPipelineStageFlags s, VkPipelineStageFlags t, uint32_t mn, const VkMemoryBarrier *m, uint32_t bn, const VkBufferMemoryBarrier *b, uint32_t in, const VkImageMemoryBarrier *i) { BEGIN; w("CmdWaitEvents %x>%x", s, t); for (uint32_t k = 0; k < n; k++) w(" n%d", ID('n', e[k])); bars(mn, m, bn, b, in, i); END; next_vkCmdWaitEvents(c, n, e, s, t, mn, m, bn, b, in, i); }
N(vkCmdPipelineBarrier2) void VKAPI_CALL r_vkCmdPipelineBarrier2(VkCommandBuffer c, const VkDependencyInfo *d) { BEGIN; w("CmdPipelineBarrier2 flags %x", d->dependencyFlags); for (uint32_t k = 0; k < d->memoryBarrierCount; k++) { const VkMemoryBarrier2 *m = &d->pMemoryBarriers[k]; w(" [mem %llx/%llx>%llx/%llx]", (unsigned long long)m->srcStageMask, (unsigned long long)m->srcAccessMask, (unsigned long long)m->dstStageMask, (unsigned long long)m->dstAccessMask); }
  for (uint32_t k = 0; k < d->bufferMemoryBarrierCount; k++) { const VkBufferMemoryBarrier2 *m = &d->pBufferMemoryBarriers[k]; w(" [b%d %llx/%llx>%llx/%llx %llu+%llu]", ID('b', m->buffer), (unsigned long long)m->srcStageMask, (unsigned long long)m->srcAccessMask, (unsigned long long)m->dstStageMask, (unsigned long long)m->dstAccessMask, (unsigned long long)m->offset, (unsigned long long)m->size); }
  for (uint32_t k = 0; k < d->imageMemoryBarrierCount; k++) { const VkImageMemoryBarrier2 *m = &d->pImageMemoryBarriers[k]; w(" [i%d %llx/%llx>%llx/%llx layout %d>%d ", ID('i', m->image), (unsigned long long)m->srcStageMask, (unsigned long long)m->srcAccessMask, (unsigned long long)m->dstStageMask, (unsigned long long)m->dstAccessMask, m->oldLayout, m->newLayout); hex(&m->subresourceRange, sizeof m->subresourceRange); w("]"); } END; next_vkCmdPipelineBarrier2(c, d); }
N(vkCmdClearColorImage) void VKAPI_CALL r_vkCmdClearColorImage(VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearColorValue *v, uint32_t n, const VkImageSubresourceRange *r) { BEGIN; w("CmdClearColorImage i%d @%d ", ID('i', i), l); hex(v, sizeof *v); w(" "); hex(r, n * sizeof *r); END; next_vkCmdClearColorImage(c, i, l, v, n, r); }
N(vkCmdFillBuffer) void VKAPI_CALL r_vkCmdFillBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) { BEGIN; w("CmdFillBuffer b%d %llu+%llu %08x", ID('b', b), (unsigned long long)o, (unsigned long long)s, v); END; next_vkCmdFillBuffer(c, b, o, s, v); }
N(vkCmdUpdateBuffer) void VKAPI_CALL r_vkCmdUpdateBuffer(VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void *p) { BEGIN; w("CmdUpdateBuffer b%d %llu ", ID('b', b), (unsigned long long)o); hexaddr(p, s); END; next_vkCmdUpdateBuffer(c, b, o, s, p); }
#define COPY(fn, SA, SK, DA, DK, R) N(fn) void VKAPI_CALL r_##fn SA { BEGIN; w("%s ", #fn); DK; hex(r, n * sizeof(R)); END; next_##fn DA; }
COPY(vkCmdCopyImage, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkImage t, VkImageLayout tl, uint32_t n, const VkImageCopy *r), , (c, s, sl, t, tl, n, r), w("i%d @%d > i%d @%d ", ID('i', s), sl, ID('i', t), tl), VkImageCopy)
COPY(vkCmdBlitImage, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkImage t, VkImageLayout tl, uint32_t n, const VkImageBlit *r, VkFilter f), , (c, s, sl, t, tl, n, r, f), w("i%d @%d > i%d @%d filter %d ", ID('i', s), sl, ID('i', t), tl, f), VkImageBlit)
COPY(vkCmdCopyBuffer, (VkCommandBuffer c, VkBuffer s, VkBuffer t, uint32_t n, const VkBufferCopy *r), , (c, s, t, n, r), w("b%d > b%d ", ID('b', s), ID('b', t)), VkBufferCopy)
COPY(vkCmdCopyImageToBuffer, (VkCommandBuffer c, VkImage s, VkImageLayout sl, VkBuffer t, uint32_t n, const VkBufferImageCopy *r), , (c, s, sl, t, n, r), w("i%d @%d > b%d ", ID('i', s), sl, ID('b', t)), VkBufferImageCopy)
COPY(vkCmdCopyBufferToImage, (VkCommandBuffer c, VkBuffer s, VkImage t, VkImageLayout tl, uint32_t n, const VkBufferImageCopy *r), , (c, s, t, tl, n, r), w("b%d > i%d @%d ", ID('b', s), ID('i', t), tl), VkBufferImageCopy)
N(vkCmdWriteTimestamp) void VKAPI_CALL r_vkCmdWriteTimestamp(VkCommandBuffer c, VkPipelineStageFlagBits s, VkQueryPool q, uint32_t i) { BEGIN; w("CmdWriteTimestamp %x q%d %u", s, ID('q', q), i); END; next_vkCmdWriteTimestamp(c, s, q, i); }
N(vkCmdResetQueryPool) void VKAPI_CALL r_vkCmdResetQueryPool(VkCommandBuffer c, VkQueryPool q, uint32_t i, uint32_t n) { BEGIN; w("CmdResetQueryPool q%d %u+%u", ID('q', q), i, n); END; next_vkCmdResetQueryPool(c, q, i, n); }
N(vkCmdSetEvent) void VKAPI_CALL r_vkCmdSetEvent(VkCommandBuffer c, VkEvent e, VkPipelineStageFlags s) { BEGIN; w("CmdSetEvent n%d %x", ID('n', e), s); END; next_vkCmdSetEvent(c, e, s); }
N(vkCmdResetEvent) void VKAPI_CALL r_vkCmdResetEvent(VkCommandBuffer c, VkEvent e, VkPipelineStageFlags s) { BEGIN; w("CmdResetEvent n%d %x", ID('n', e), s); END; next_vkCmdResetEvent(c, e, s); }
N(vkGetBufferDeviceAddress) VkDeviceAddress VKAPI_CALL r_vkGetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo *i) { BEGIN; VkDeviceAddress r = next_vkGetBufferDeviceAddress(d, i); uint64_t size = 0; for (int k = nbufs; k-- && !size;) if (bufs[k].h == (uint64_t)i->buffer) size = bufs[k].size;
  if (naddr < (int)COUNT(addr)) { addr[naddr].at = r; addr[naddr].size = size; addr[naddr++].buf = ID('b', i->buffer); } w("GetBufferDeviceAddress b%d", ID('b', i->buffer)); END; return r; }
N(vkGetDescriptorEXT) void VKAPI_CALL r_vkGetDescriptorEXT(VkDevice d, const VkDescriptorGetInfoEXT *i, size_t s, void *p) { BEGIN; w("GetDescriptorEXT type %d size %zu", i->type, s); if (i->type == 2 && i->data.pSampledImage) w(" v%d @%d", ID('v', i->data.pSampledImage->imageView), i->data.pSampledImage->imageLayout); if (i->type == 3 && i->data.pStorageImage) w(" v%d @%d", ID('v', i->data.pStorageImage->imageView), i->data.pStorageImage->imageLayout); if ((i->type == 6 || i->type == 7) && i->data.pStorageBuffer) w(" range %llu", (unsigned long long)i->data.pStorageBuffer->range); END; next_vkGetDescriptorEXT(d, i, s, p); }
N(vkCmdBindDescriptorBuffersEXT) void VKAPI_CALL r_vkCmdBindDescriptorBuffersEXT(VkCommandBuffer c, uint32_t n, const VkDescriptorBufferBindingInfoEXT *b) { BEGIN; w("CmdBindDescriptorBuffersEXT"); for (uint32_t i = 0; i < n; i++) w(" usage %x", b[i].usage); END; next_vkCmdBindDescriptorBuffersEXT(c, n, b); }
N(vkCmdSetDescriptorBufferOffsetsEXT) void VKAPI_CALL r_vkCmdSetDescriptorBufferOffsetsEXT(VkCommandBuffer c, VkPipelineBindPoint b, VkPipelineLayout l, uint32_t f, uint32_t n, const uint32_t *x, const VkDeviceSize *o) { BEGIN; w("CmdSetDescriptorBufferOffsetsEXT p%d from %u ", ID('p', l), f); hex(x, n * 4); w(" "); hex(o, n * 8); END; next_vkCmdSetDescriptorBufferOffsetsEXT(c, b, l, f, n, x, o); }
N(vkCmdBindDescriptorBufferEmbeddedSamplersEXT) void VKAPI_CALL r_vkCmdBindDescriptorBufferEmbeddedSamplersEXT(VkCommandBuffer c, VkPipelineBindPoint b, VkPipelineLayout l, uint32_t s) { BEGIN; w("CmdBindDescriptorBufferEmbeddedSamplersEXT p%d %u", ID('p', l), s); END; next_vkCmdBindDescriptorBufferEmbeddedSamplersEXT(c, b, l, s); }

#define ALL(X) X(vkCreateBuffer) X(vkCreateImage) X(vkCreateImageView) X(vkCreateSampler) X(vkCreateShaderModule) X(vkCreateDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkCreateDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateComputePipelines) X(vkAllocateMemory) X(vkBindBufferMemory) X(vkBindImageMemory) X(vkMapMemory) X(vkUnmapMemory) \
  X(vkDestroyBuffer) X(vkDestroyImage) X(vkDestroyImageView) X(vkDestroySampler) X(vkDestroyShaderModule) X(vkDestroyDescriptorSetLayout) X(vkDestroyPipelineLayout) X(vkDestroyDescriptorPool) X(vkDestroyPipeline) X(vkFreeMemory) X(vkDestroyEvent) X(vkDestroyQueryPool) X(vkDestroyFence) X(vkCreateEvent) X(vkSetEvent) X(vkResetEvent) X(vkCreateQueryPool) X(vkCreateFence) X(vkGetQueryPoolResults) \
  X(vkBeginCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdWaitEvents) X(vkCmdPipelineBarrier2) X(vkCmdClearColorImage) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdCopyBuffer) X(vkCmdCopyImageToBuffer) X(vkCmdCopyBufferToImage) X(vkCmdWriteTimestamp) X(vkCmdResetQueryPool) X(vkCmdSetEvent) X(vkCmdResetEvent) \
  X(vkGetBufferDeviceAddress) X(vkGetDescriptorEXT) X(vkCmdBindDescriptorBuffersEXT) X(vkCmdSetDescriptorBufferOffsetsEXT) X(vkCmdBindDescriptorBufferEmbeddedSamplersEXT)

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rec_gdpa(VkDevice d, const char *name);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rec_gipa(VkInstance i, const char *name);
static VKAPI_ATTR VkResult VKAPI_CALL r_vkCreateInstance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *o) {
  Chain *c = (Chain *)ci->pNext; while (c && !(c->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && c->function == 0)) c = (Chain *)c->pNext;
  next_gipa = c->link->gipa; c->link = c->link->next; VkResult r = ((PFN_vkCreateInstance)next_gipa(NULL, "vkCreateInstance"))(ci, a, o); if (!r) instance = *o; return r; }
static void feats(const VkBaseInStructure *p) { for (; p; p = p->pNext) { size_t n = 0; switch ((int)p->sType) { case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: n = sizeof(VkPhysicalDeviceVulkan11Features); break; case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: n = sizeof(VkPhysicalDeviceVulkan12Features); break; case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: n = sizeof(VkPhysicalDeviceVulkan13Features); break; case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: n = sizeof(VkPhysicalDeviceFeatures2); break; } w(" +%d ", p->sType); if (n) hex((const char *)p + 16, n - 16); } }
static VKAPI_ATTR VkResult VKAPI_CALL r_vkCreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *o) {
  Chain *c = (Chain *)ci->pNext; while (c && !(c->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && c->function == 0)) c = (Chain *)c->pNext;
  next_gdpa = (PFN_vkGetDeviceProcAddr)c->link->gdpa; PFN_vkGetInstanceProcAddr g = c->link->gipa; c->link = c->link->next;
  const char *f = getenv("RECORD_FILE"); if (f && !out && (out = fopen(f, "w"))) setvbuf(out, NULL, _IOLBF, 0);
  BEGIN; w("CreateDevice"); for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) w(" %s", ci->ppEnabledExtensionNames[i]); feats((const VkBaseInStructure *)ci->pNext); if (ci->pEnabledFeatures) { w(" features "); hex(ci->pEnabledFeatures, sizeof *ci->pEnabledFeatures); } END;
  VkResult r = ((PFN_vkCreateDevice)g(instance, "vkCreateDevice"))(pd, ci, a, o); if (r) return r;
#define LOAD(n) next_##n = (PFN_##n)next_gdpa(*o, #n);
  ALL(LOAD) return r; }
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rec_gdpa(VkDevice d, const char *name) {
#define HOOK(n) if (!strcmp(name, #n)) return next_##n ? (PFN_vkVoidFunction)r_##n : NULL;
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)rec_gdpa; ALL(HOOK) return next_gdpa(d, name); }
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL rec_gipa(VkInstance i, const char *name) {
  if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)r_vkCreateInstance; if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)r_vkCreateDevice;
  if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)rec_gipa; if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)rec_gdpa; return next_gipa ? next_gipa(i, name) : NULL; }
typedef struct Negotiate { int sType; void *pNext; uint32_t version; PFN_vkGetInstanceProcAddr gipa; PFN_vkGetDeviceProcAddr gdpa; void *gpdpa; } Negotiate;
EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(Negotiate *n) { n->version = 2; n->gipa = rec_gipa; n->gdpa = rec_gdpa; n->gpdpa = NULL; return VK_SUCCESS; }
__attribute__((destructor)) static void done(void) { if (out) fclose(out); }
