// Acts like a game with DLSS on, for testing the layer without one. It draws a small moving scene
// on the CPU, hands each frame to the layer the way the bridge DLLs do (the mailbox and doorbell
// in fsr4_seam_proto.h), and prints a checksum of every upscaled picture.
//
//   replay SCENARIO [FRAMES] [DUMP_PREFIX]
//
// The layer is loaded by the Vulkan loader as usual (VK_INSTANCE_LAYERS, VK_LAYER_PATH), and the
// backend comes from WINLATOR_FSR4_BACKEND, so two builds of the layer can be run on the same
// frames and compared. compare.sh does that. With REPLAY_DRY=1 the upscaling frames are recorded
// but never run on the GPU.
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "fsr4_seam_proto.h"

// Vulkan is opened at run time, as Wine does. A program linked to libvulkan is a different case.
static void *vk;
#define V(n) ((PFN_##n)dlsym(vk, #n))
#define CK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s = %d\n", #x, r_); exit(1); } } while (0)

typedef struct Scenario {
  const char *name;
  uint32_t rw, rh, ow, oh;
  VkFormat color, depth, motion, out;
  uint32_t flags, api, quality;
  float sharpness, pre_exposure, mv_sx, mv_sy;
  int reset_at;      // frame that asks for a history reset, or -1
  int resize_at;     // frame from which the render size shrinks, or -1
  int reactive, exposure;
} Scenario;

#define F WLFSR4_FLAG_
static const Scenario scenarios[] = {
  { "perf", 320, 180, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DEPTH_INVERTED, WLFSR4_API_NGX_VK, WLFSR4_QUALITY_PERF, 0.4f, 1.0f, 1.0f, 1.0f, -1, -1, 0, 0 },
  { "quality", 426, 240, 640, 360, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    WLFSR4_FLAG_SRGB_OUT | WLFSR4_FLAG_SHARPEN, WLFSR4_API_NGX_DX12, WLFSR4_QUALITY_QUALITY, 0.8f, 1.0f, -1.0f, 1.0f, -1, -1, 0, 0 },
  { "displaymv", 320, 180, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DISPLAY_RES_MV | WLFSR4_FLAG_MV_JITTERED | WLFSR4_FLAG_AUTO_EXPOSURE, WLFSR4_API_FSR3_DX12, WLFSR4_QUALITY_PERF, 0.0f, 0.5f, 1.0f, -1.0f, 2, -1, 0, 0 },
  { "masks", 320, 180, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DEPTH_INVERTED, WLFSR4_API_NGX_DX12, WLFSR4_QUALITY_AUTO, 1.0f, 2.0f, 1.0f, 1.0f, -1, -1, 1, 1 },
  { "resize", 320, 180, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR, WLFSR4_API_FFX_VK, WLFSR4_QUALITY_BALANCED, 0.3f, 1.0f, 1.0f, 1.0f, -1, 2, 0, 0 },
  { "ultra", 214, 120, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_RESET, WLFSR4_API_XESS_VK, WLFSR4_QUALITY_ULTRA_PERF, 0.5f, 1.0f, 1.0f, 1.0f, 0, -1, 0, 0 },
  { "hd", 960, 540, 1920, 1080, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DEPTH_INVERTED, WLFSR4_API_NGX_VK, WLFSR4_QUALITY_PERF, 0.4f, 1.0f, 1.0f, 1.0f, -1, -1, 0, 0 },
  { "hdquality", 1280, 720, 1920, 1080, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM,
    WLFSR4_FLAG_SRGB_OUT, WLFSR4_API_NGX_DX12, WLFSR4_QUALITY_QUALITY, 0.8f, 1.0f, -1.0f, 1.0f, 2, -1, 0, 1 },
  { "hddisplaymv", 720, 480, 1280, 720, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DISPLAY_RES_MV | WLFSR4_FLAG_MV_JITTERED | WLFSR4_FLAG_AUTO_EXPOSURE, WLFSR4_API_FSR3_DX12, WLFSR4_QUALITY_BALANCED, 0.0f, 0.5f, 1.0f, -1.0f, -1, 2, 0, 0 },
  { "qhd", 1280, 720, 2560, 1440, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR | WLFSR4_FLAG_DEPTH_INVERTED, WLFSR4_API_XESS_DX12, WLFSR4_QUALITY_PERF, 0.6f, 1.5f, 1.0f, 1.0f, -1, -1, 1, 0 },
  { "native", 640, 360, 640, 360, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
    WLFSR4_FLAG_HDR, WLFSR4_API_NGX_VK, WLFSR4_QUALITY_NATIVE_AA, 0.5f, 1.0f, 1.0f, 1.0f, -1, -1, 0, 0 },
};

static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev; static VkQueue queue; static uint32_t qf;
static VkPhysicalDeviceMemoryProperties mp;
#define P(n) static PFN_##n n##_
P(vkCreateBuffer); P(vkGetBufferMemoryRequirements); P(vkAllocateMemory); P(vkBindBufferMemory); P(vkMapMemory);
P(vkCreateImage); P(vkGetImageMemoryRequirements); P(vkBindImageMemory); P(vkCreateImageView); P(vkCmdUpdateBuffer);
P(vkCmdPipelineBarrier); P(vkCmdCopyBufferToImage); P(vkCmdCopyImageToBuffer); P(vkCmdClearColorImage);
P(vkCreateCommandPool); P(vkAllocateCommandBuffers); P(vkBeginCommandBuffer); P(vkEndCommandBuffer);
P(vkQueueSubmit); P(vkQueueWaitIdle); P(vkGetDeviceQueue); P(vkDestroyDevice); P(vkDeviceWaitIdle);

static uint32_t crc32(const uint8_t *p, size_t n) {
  uint32_t c = ~0u;
  while (n--) { c ^= *p++; for (int k = 0; k < 8; k++) c = c >> 1 ^ (0xEDB88320u & -(c & 1)); }
  return ~c;
}
static uint16_t half(float f) {
  union { float f; uint32_t u; } v = { f }; uint32_t s = v.u >> 16 & 0x8000; int e = (int)(v.u >> 23 & 255) - 112; uint32_t m = v.u & 0x7fffff;
  if (e <= 0) return s; if (e >= 31) return s | 0x7bff; return s | e << 10 | m >> 13;
}
static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((bits & 1u << i) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  exit(2);
}
typedef struct { VkBuffer b; VkDeviceMemory m; void *p; } Buf;
static Buf buffer(VkDeviceSize n, VkBufferUsageFlags u) {
  Buf r; VkMemoryRequirements q; VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = u };
  CK(vkCreateBuffer_(dev, &ci, NULL, &r.b)); vkGetBufferMemoryRequirements_(dev, r.b, &q);
  VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = mem_type(q.memoryTypeBits, 6) };
  CK(vkAllocateMemory_(dev, &ai, NULL, &r.m)); CK(vkBindBufferMemory_(dev, r.b, r.m, 0)); CK(vkMapMemory_(dev, r.m, 0, n, 0, &r.p)); return r;
}
static uint32_t texel(VkFormat f) {
  switch (f) { case VK_FORMAT_R16G16B16A16_SFLOAT: return 8; case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: return 4; case VK_FORMAT_R8_UNORM: return 1; default: exit(3); }
}
typedef struct { VkImage i; VkFormat f; uint32_t w, h; VkImageAspectFlags a; Buf up; VkImageLayout l; } Img;
static Img image(VkFormat f, uint32_t w, uint32_t h, VkImageUsageFlags u) {
  Img r = { .f = f, .w = w, .h = h, .a = f == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT };
  VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = { w, h, 1 }, .mipLevels = 1, .arrayLayers = 1, .samples = 1,
    .usage = u | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT };
  VkMemoryRequirements q; VkDeviceMemory m; CK(vkCreateImage_(dev, &ci, NULL, &r.i)); vkGetImageMemoryRequirements_(dev, r.i, &q);
  VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = q.size, .memoryTypeIndex = mem_type(q.memoryTypeBits, 0) };
  CK(vkAllocateMemory_(dev, &ai, NULL, &m)); CK(vkBindImageMemory_(dev, r.i, m, 0));
  r.up = buffer((VkDeviceSize)w * h * texel(f), VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT); return r;
}
static void barrier(VkCommandBuffer c, Img *i, VkImageLayout to) {
  VkImageMemoryBarrier b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    .oldLayout = i->l, .newLayout = to, .srcQueueFamilyIndex = ~0u, .dstQueueFamilyIndex = ~0u, .image = i->i, .subresourceRange = { i->a, 0, 1, 0, 1 } };
  vkCmdPipelineBarrier_(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b); i->l = to;
}
static void upload(VkCommandBuffer c, Img *i, VkImageLayout after) {
  barrier(c, i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  VkBufferImageCopy r = { .imageSubresource = { i->a, 0, 0, 1 }, .imageExtent = { i->w, i->h, 1 } };
  vkCmdCopyBufferToImage_(c, i->up.b, i->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r); barrier(c, i, after);
}
static void put(Img *im, uint32_t x, uint32_t y, const float v[4]) {
  uint8_t *p = (uint8_t *)im->up.p + ((size_t)y * im->w + x) * texel(im->f);
  switch (im->f) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: for (int k = 0; k < 4; k++) ((uint16_t *)p)[k] = half(v[k]); break;
    case VK_FORMAT_R16G16_SFLOAT: for (int k = 0; k < 2; k++) ((uint16_t *)p)[k] = half(v[k]); break;
    case VK_FORMAT_R8G8B8A8_UNORM: for (int k = 0; k < 4; k++) p[k] = (uint8_t)(fminf(fmaxf(v[k], 0), 1) * 255 + .5f); break;
    case VK_FORMAT_R8_UNORM: p[0] = (uint8_t)(fminf(fmaxf(v[0], 0), 1) * 255 + .5f); break;
    default: memcpy(p, v, 4);
  }
}
// a striped background sliding right, with a disc in front moving the other way
static float scene(float x, float y, int t, float rgb[4], float mv[4], float *depth) {
  float bx = x - .01f * t, cx = .7f - .02f * t, cy = .5f + .01f * t, dx = (x - cx) * 1.78f, dy = y - cy;
  int disc = dx * dx + dy * dy < .04f;
  float s = disc ? .5f + .5f * sinf(60 * dx) * sinf(60 * dy) : .5f + .5f * sinf(bx * 90 + y * 40);
  rgb[0] = disc ? 1.6f * s : .2f + .6f * s; rgb[1] = disc ? .3f * s : .3f + .3f * y; rgb[2] = disc ? .1f : s * bx; rgb[3] = 1;
  mv[0] = disc ? .02f : -.01f; mv[1] = disc ? -.01f : 0; mv[2] = mv[3] = 0; *depth = disc ? .8f : .1f + .2f * y; return s;
}

int main(int argc, char **argv) {
  const Scenario *s = NULL; int frames = argc > 2 ? atoi(argv[2]) : 5; const char *dump = argc > 3 ? argv[3] : NULL;
  for (size_t i = 0; argc > 1 && i < sizeof scenarios / sizeof *scenarios; i++) if (!strcmp(argv[1], scenarios[i].name)) s = &scenarios[i];
  if (!s) { for (size_t i = 0; i < sizeof scenarios / sizeof *scenarios; i++) puts(scenarios[i].name); return 2; }
  if (!(vk = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL))) { fprintf(stderr, "%s\n", dlerror()); return 1; }
  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "replay", .apiVersion = VK_API_VERSION_1_3 };
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app }; CK(V(vkCreateInstance)(&ici, NULL, &inst));
  uint32_t n = 1; V(vkEnumeratePhysicalDevices)(inst, &n, &pd); V(vkGetPhysicalDeviceMemoryProperties)(pd, &mp);
  VkPhysicalDeviceProperties props; V(vkGetPhysicalDeviceProperties)(pd, &props);
  VkQueueFamilyProperties qp[16]; n = 16; V(vkGetPhysicalDeviceQueueFamilyProperties)(pd, &n, qp); for (qf = 0; qf < n && !(qp[qf].queueFlags & VK_QUEUE_COMPUTE_BIT); qf++) {}
  float pr = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &pr };
  VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci }; CK(V(vkCreateDevice)(pd, &dci, NULL, &dev));
#undef P
#define P(n) n##_ = (PFN_##n)V(vkGetDeviceProcAddr)(dev, #n)
  P(vkCreateBuffer); P(vkGetBufferMemoryRequirements); P(vkAllocateMemory); P(vkBindBufferMemory); P(vkMapMemory);
  P(vkCreateImage); P(vkGetImageMemoryRequirements); P(vkBindImageMemory); P(vkCreateImageView); P(vkCmdUpdateBuffer);
  P(vkCmdPipelineBarrier); P(vkCmdCopyBufferToImage); P(vkCmdCopyImageToBuffer); P(vkCmdClearColorImage);
  P(vkCreateCommandPool); P(vkAllocateCommandBuffers); P(vkBeginCommandBuffer); P(vkEndCommandBuffer);
  P(vkQueueSubmit); P(vkQueueWaitIdle); P(vkGetDeviceQueue); P(vkDestroyDevice); P(vkDeviceWaitIdle);
  vkGetDeviceQueue_(dev, qf, 0, &queue);

  Buf mail = buffer(WLFSR4_MAILBOX_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT); memset(mail.p, 0, WLFSR4_MAILBOX_BYTES);
  WlFsr4Mailbox *mb = mail.p; mb->magic = WLFSR4_MAILBOX_MAGIC; mb->version = WLFSR4_PROTO_VERSION;
  Buf mark = buffer(WLFSR4_MARKER_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  uint32_t mw = s->flags & WLFSR4_FLAG_DISPLAY_RES_MV ? s->ow : s->rw, mh = s->flags & WLFSR4_FLAG_DISPLAY_RES_MV ? s->oh : s->rh;
  Img color = image(s->color, s->rw, s->rh, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT), depth = image(s->depth, s->rw, s->rh, s->depth == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : 0);
  Img motion = image(s->motion, mw, mh, 0), out = image(s->out, s->ow, s->oh, VK_IMAGE_USAGE_STORAGE_BIT);
  Img react = image(VK_FORMAT_R8_UNORM, s->rw, s->rh, 0), expo = image(VK_FORMAT_R32_SFLOAT, 1, 1, 0);
  VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = 2, .queueFamilyIndex = qf }; VkCommandPool pool; CK(vkCreateCommandPool_(dev, &pci, NULL, &pool));
  VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1 }; VkCommandBuffer cb; CK(vkAllocateCommandBuffers_(dev, &cai, &cb));
  VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = 1 }; VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };

  CK(vkBeginCommandBuffer_(cb, &bi)); WlFsr4DoorbellPayload pay = { WLFSR4_HELLO_MAGIC, 7 }; vkCmdUpdateBuffer_(cb, mark.b, 0, sizeof pay, &pay); CK(vkEndCommandBuffer_(cb)); CK(vkQueueSubmit_(queue, 1, &si, 0)); CK(vkQueueWaitIdle_(queue));
  printf("%s on %s: hello ack %llx caps %llx ctrl %llx\n", s->name, props.deviceName, (unsigned long long)mb->ack, (unsigned long long)mb->layer_caps, (unsigned long long)mb->live_ctrl);

  for (int t = 0; t < frames; t++) {
    uint32_t rw = s->rw, rh = s->rh; if (s->resize_at >= 0 && t >= s->resize_at) { rw = rw * 3 / 4 & ~1u; rh = rh * 3 / 4 & ~1u; }
    static const float jx[8] = { 0, -.25f, .25f, -.375f, .125f, -.125f, .375f, -.4375f }, jy[8] = { -.1667f, .1667f, -.3889f, -.0556f, .2778f, -.2778f, .0556f, .3889f };
    float jitx = jx[t & 7], jity = jy[t & 7], c[4], m[4], z;
    for (uint32_t y = 0; y < s->rh; y++) for (uint32_t x = 0; x < s->rw; x++) {
      float sv = scene((x + .5f + jitx) / rw, (y + .5f + jity) / rh, t, c, m, &z); put(&color, x, y, c);
      if (s->flags & WLFSR4_FLAG_DEPTH_INVERTED) z = z; else z = 1 - z; float d4[4] = { z }; put(&depth, x, y, d4); float r4[4] = { sv > .9f }; put(&react, x, y, r4);
    }
    for (uint32_t y = 0; y < mh; y++) for (uint32_t x = 0; x < mw; x++) { scene((x + .5f) / mw, (y + .5f) / mh, t, c, m, &z); m[0] *= rw * s->mv_sx; m[1] *= rh * s->mv_sy; put(&motion, x, y, m); }
    float e4[4] = { .7f + .1f * t }; put(&expo, 0, 0, e4);

    CK(vkBeginCommandBuffer_(cb, &bi)); upload(cb, &color, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); upload(cb, &depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    upload(cb, &motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); upload(cb, &react, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); upload(cb, &expo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier(cb, &out, VK_IMAGE_LAYOUT_GENERAL); VkClearColorValue cc = { { 1, 0, 1, 1 } }; VkImageSubresourceRange sr = { 1, 0, 1, 0, 1 }; vkCmdClearColorImage_(cb, out.i, VK_IMAGE_LAYOUT_GENERAL, &cc, 1, &sr); barrier(cb, &out, VK_IMAGE_LAYOUT_GENERAL);
    uint64_t seq = 100 + t; WlFsr4FrameDesc f; memset(&f, 0, sizeof f); f.seq = seq;
#define REF(img) (WlFsr4ImageRef){ .vk_image = (uint64_t)img.i, .vk_format = img.f, .vk_layout = img.l, .width = img.w, .height = img.h, .aspect = img.a }
    f.color = REF(color); f.depth = REF(depth); f.motion = REF(motion); f.output = REF(out); if (s->reactive) f.reactive = REF(react); if (s->exposure) f.exposure = REF(expo);
    f.render_w = rw; f.render_h = rh; f.output_w = s->ow; f.output_h = s->oh; f.jitter_x = jitx; f.jitter_y = jity; f.mv_scale_x = s->mv_sx; f.mv_scale_y = s->mv_sy;
    f.pre_exposure = s->pre_exposure; f.sharpness = s->sharpness; f.frame_time_ms = 16.6f; f.camera_near = .1f; f.camera_far = 1000; f.camera_fov_y = 1.05f;
    f.flags = s->flags & ~(s->reset_at >= 0 && t != s->reset_at ? WLFSR4_FLAG_RESET : 0u); if (t == s->reset_at) f.flags |= WLFSR4_FLAG_RESET; f.api_source = s->api; f.quality_mode = s->quality;
    mb->slots[seq % WLFSR4_SLOTS] = f; pay = (WlFsr4DoorbellPayload){ WLFSR4_DOORBELL_MAGIC, seq }; vkCmdUpdateBuffer_(cb, mark.b, 0, sizeof pay, &pay);
    unsigned long long ack = mb->ack; unsigned st = mb->last_status;
    barrier(cb, &out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL); VkBufferImageCopy r = { .imageSubresource = { 1, 0, 0, 1 }, .imageExtent = { out.w, out.h, 1 } };
    vkCmdCopyImageToBuffer_(cb, out.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.up.b, 1, &r); CK(vkEndCommandBuffer_(cb));
    if (getenv("REPLAY_DRY")) { printf("frame %d ack %llx status %u not run\n", t, ack, st); continue; }
    CK(vkQueueSubmit_(queue, 1, &si, 0)); CK(vkQueueWaitIdle_(queue));
    size_t bytes = (size_t)out.w * out.h * texel(out.f); printf("frame %d ack %llx status %u picture %08x\n", t, ack, st, crc32(out.up.p, bytes)); fflush(stdout);
    if (dump) { char fn[256]; snprintf(fn, sizeof fn, "%s-%d.raw", dump, t); FILE *o = fopen(fn, "wb"); if (o) { fwrite(out.up.p, 1, bytes, o); fclose(o); } }
  }
  CK(vkDeviceWaitIdle_(dev)); vkDestroyDevice_(dev, NULL); V(vkDestroyInstance)(inst, NULL);
  return 0;
}
