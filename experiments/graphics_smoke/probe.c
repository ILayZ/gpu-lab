#define _POSIX_C_SOURCE 200809L
#include <GL/gl.h>
#include <GL/glx.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SIZE 64
#define SAMPLES 12

static double now_ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec * 1000.0 + t.tv_nsec / 1000000.0;
}
static void json_string(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') printf("\\%c", *p);
        else if (*p < 32 || *p >= 127) printf("\\u%04x", (unsigned)*p);
        else putchar(*p);
    }
    putchar('"');
}
static int software_name(const char *s) {
    return strstr(s, "llvmpipe") || strstr(s, "lavapipe") ||
           strstr(s, "softpipe") || strstr(s, "SwiftShader") ||
           strstr(s, "Software") || strstr(s, "software");
}
/* Proves Vulkan device + graphics queue creation and empty submission, not a
 * Vulkan rendered frame. The actual scene is rendered by OpenGL below. */
static int vk_probe(int ci, VkPhysicalDeviceProperties *props) {
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDevice *physical = NULL, selected = VK_NULL_HANDLE;
    VkQueueFamilyProperties *families = NULL;
    uint32_t count = 0, family_count = 0, matched = 0, family = UINT32_MAX;
    int success = 0;
    VkApplicationInfo app = {.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName="GPU Lab original graphics smoke", .apiVersion=VK_API_VERSION_1_0};
    VkInstanceCreateInfo create = {.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo=&app};
    if (vkCreateInstance(&create, NULL, &instance) != VK_SUCCESS) goto done;
    if (vkEnumeratePhysicalDevices(instance, &count, NULL) != VK_SUCCESS ||
        count == 0 || count > 64) goto done;
    physical = calloc(count, sizeof(*physical));
    if (!physical || vkEnumeratePhysicalDevices(instance, &count, physical) != VK_SUCCESS) goto done;
    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(physical[i], &p);
        int software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && software_name(p.deviceName);
        int hardware = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
            p.vendorID == 0x10de && !software_name(p.deviceName);
        if ((ci && software) || (!ci && hardware)) {
            ++matched;
            selected = physical[i];
            *props = p;
        }
    }
    /* Reject ambiguous devices instead of silently reporting the wrong GPU. */
    if (matched != 1) goto done;
    vkGetPhysicalDeviceQueueFamilyProperties(selected, &family_count, NULL);
    if (!family_count || family_count > 256) goto done;
    families = calloc(family_count, sizeof(*families));
    if (!families) goto done;
    vkGetPhysicalDeviceQueueFamilyProperties(selected, &family_count, families);
    for (uint32_t i = 0; i < family_count; ++i) {
        if (families[i].queueCount && (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            family = i;
            break;
        }
    }
    if (family == UINT32_MAX) goto done;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_create = {.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex=family, .queueCount=1, .pQueuePriorities=&priority};
    VkDeviceCreateInfo device_create = {.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount=1, .pQueueCreateInfos=&queue_create};
    if (vkCreateDevice(selected, &device_create, NULL, &device) != VK_SUCCESS) goto done;
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    VkFenceCreateInfo fence_create = {.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(device, &fence_create, NULL, &fence) != VK_SUCCESS) goto done;
    if (vkQueueSubmit(queue, 0, NULL, fence) != VK_SUCCESS) goto done;
    if (vkWaitForFences(device, 1, &fence, VK_TRUE, 2000000000ULL) != VK_SUCCESS) goto done;
    success = 1;
done:
    /* External CLI watchdog bounds all driver calls. */
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, NULL);
        vkDestroyDevice(device, NULL);
    }
    if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, NULL);
    free(families);
    free(physical);
    return success;
}

static unsigned char component(unsigned long pixel, unsigned long mask) {
    if (!mask) return 0;
    unsigned long shifted = mask;
    unsigned shift = 0;
    while ((shifted & 1UL) == 0) { shifted >>= 1; ++shift; }
    return (unsigned char)((((pixel & mask) >> shift) * 255UL + shifted/2) / shifted);
}
static void rgb(XImage *img, int x, int y, unsigned char c[3]) {
    unsigned long pixel = XGetPixel(img, x, y);
    c[0] = component(pixel, img->red_mask);
    c[1] = component(pixel, img->green_mask);
    c[2] = component(pixel, img->blue_mask);
}
static int save_ppm(const char *name, XImage *img) {
    FILE *f = fopen(name, "wb");
    if (!f) return 0;
    int ok = fprintf(f, "P6\n%d %d\n255\n", SIZE, SIZE) > 0;
    for (int y=0; y<SIZE && ok; ++y) {
        unsigned char row[SIZE*3];
        for (int x=0; x<SIZE; ++x) rgb(img, x, y, row + x*3);
        ok = fwrite(row, 1, sizeof(row), f) == sizeof(row);
    }
    return fclose(f) == 0 && ok;
}
static int draw_capture(Display *d, Window w, int state, const char *path) {
    glViewport(0, 0, SIZE, SIZE);
    glDisable(GL_DITHER);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    if (state) glColor3ub(40, 220, 70);
    else glColor3ub(220, 50, 40);
    glBegin(GL_TRIANGLES);
    glVertex2f(-0.8f, -0.8f);
    glVertex2f(0.8f, -0.8f);
    glVertex2f(0.0f, 0.8f);
    glEnd();
    glFinish();
    glXSwapBuffers(d, w);
    glXWaitGL();
    XSync(d, False);
    if (glGetError() != GL_NO_ERROR) return 0;
    // Capture only the window created by this process, never the desktop.
    XImage *img = XGetImage(d, w, 0, 0, SIZE, SIZE, AllPlanes, ZPixmap);
    if (!img) return 0;
    unsigned char center[3], corner[3];
    rgb(img, SIZE/2, SIZE/2, center);
    rgb(img, 1, 1, corner);
    int ok = state ? center[1] >= 180 && center[0] <= 90 && center[2] <= 110
                   : center[0] >= 180 && center[1] <= 90 && center[2] <= 90;
    ok = ok && corner[0] <= 20 && corner[1] <= 20 && corner[2] <= 20;
    if (ok && path) ok = save_ppm(path, img);
    XDestroyImage(img);
    return ok;
}
static int local_key(Display *d, Window w, KeyCode key) {
    XEvent out = {0};
    out.xkey.type = KeyPress;
    out.xkey.display = d;
    out.xkey.window = w;
    out.xkey.keycode = key;
    out.xkey.same_screen = True;
    // Address precisely our own window; no focus, root-window input or XTest.
    if (!XSendEvent(d, w, False, KeyPressMask, &out)) return 0;
    XFlush(d);
    double until = now_ms() + 2000;
    struct timespec pause = {.tv_nsec=1000000};
    while (now_ms() < until) {
        XEvent in;
        if (XCheckTypedWindowEvent(d, w, KeyPress, &in) &&
            in.xkey.window == w && in.xkey.send_event && in.xkey.keycode == key) return 1;
        nanosleep(&pause, NULL);
    }
    return 0;
}
int main(int argc, char **argv) {
    int ci = argc == 2 && !strcmp(argv[1], "--software-ci");
    if (argc != 1 && !ci) { fprintf(stderr, "unsupported arguments\n"); return 2; }
    int rc = 2;
    Display *d = NULL;
    XVisualInfo *visual = NULL;
    GLXContext context = NULL;
    Window window = 0;
    Colormap cmap = 0;
    VkPhysicalDeviceProperties props = {0};
    double samples[SAMPLES];
    const char *reason = "Vulkan graphics queue unavailable or device not verified";
    if (!vk_probe(ci, &props)) goto done;
    reason = "No accessible X11 display; no attempt to modify host/privileges";
    d = XOpenDisplay(NULL);
    if (!d) goto done;
    int screen = DefaultScreen(d);
    int config[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8,
        GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None};
    reason = "No compatible GLX visual";
    visual = glXChooseVisual(d, screen, config);
    if (!visual) goto done;
    cmap = XCreateColormap(d, RootWindow(d, screen), visual->visual, AllocNone);
    XSetWindowAttributes attrs = {.colormap=cmap,
        .event_mask=KeyPressMask|StructureNotifyMask|ExposureMask,
        .override_redirect=True};
    window = XCreateWindow(d, RootWindow(d, screen), 0, 0, SIZE, SIZE, 0,
        visual->depth, InputOutput, visual->visual, CWColormap|CWEventMask|CWOverrideRedirect, &attrs);
    reason = "GLX context or own window unavailable";
    if (!window) goto done;
    XStoreName(d, window, "GPU Lab original synthetic triangle");
    context = glXCreateContext(d, visual, NULL, True);
    if (!context || !glXMakeCurrent(d, window, context)) goto done;
    XMapRaised(d, window);
    XSync(d, False);
    const char *vendor = (const char *)glGetString(GL_VENDOR);
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *version = (const char *)glGetString(GL_VERSION);
    int direct = glXIsDirect(d, context);
    reason = "OpenGL renderer does not match required device/mode";
    if (!vendor || !renderer || !version) goto done;
    if (ci) {
        if (!software_name(renderer)) goto done;
    } else {
        if (!direct || !strstr(vendor, "NVIDIA") || software_name(renderer) ||
            !strstr(renderer, props.deviceName)) goto done;
    }
    reason = "baseline original triangle capture verification failed";
    if (!draw_capture(d, window, 0, "before.ppm")) goto done;
    KeyCode key = XKeysymToKeycode(d, XK_F8);
    reason = "synthetic input or subsequent own-window capture failed";
    if (!key) goto done;
    int state = 0;
    for (int i=0; i<SAMPLES; ++i) {
        double start = now_ms();
        if (!local_key(d, window, key)) goto done;
        state = !state;
        if (!draw_capture(d, window, state, NULL)) goto done;
        samples[i] = now_ms() - start;
    }
    if (!local_key(d, window, key)) goto done;
    state = !state;
    if (!draw_capture(d, window, state, "after.ppm")) goto done;
    printf("{\"mode\":\"%s\",\"hardware_verified\":%s,\"vulkan_graphics_queue_submitted\":true,"
           "\"vulkan_device\":", ci ? "software_ci" : "hardware", ci ? "false" : "true");
    json_string(props.deviceName);
    printf(",\"vulkan_vendor_id\":%u,\"vulkan_device_type\":%u,\"gl_vendor\":",
           props.vendorID, props.deviceType);
    json_string(vendor);
    printf(",\"gl_renderer\":"); json_string(renderer);
    printf(",\"gl_version\":"); json_string(version);
    printf(",\"gl_direct\":%s,\"input_to_capture_ms\":[", direct ? "true" : "false");
    for (int i=0;i<SAMPLES;++i) printf("%s%.6f", i ? "," : "", samples[i]);
    printf("]}\n");
    rc = 0;
done:
    if (context) { glXMakeCurrent(d, None, NULL); glXDestroyContext(d, context); }
    if (window) XDestroyWindow(d, window);
    if (cmap) XFreeColormap(d, cmap);
    if (visual) XFree(visual);
    if (d) XCloseDisplay(d);
    if (rc) fprintf(stderr, "%s\n", reason);
    return rc;
}
