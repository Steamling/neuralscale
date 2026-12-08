// Linux stand-in for Android's <android/log.h>. The layer logs through __android_log_print;
// here that goes to stderr, which Proton and Steam keep in the game's log.
//
// NEURALSCALE_LOG picks how much is printed: 0 = errors only, 1 = also warnings (the default),
// 2 = also info, 3 = everything.
#pragma once

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum android_LogPriority {
    ANDROID_LOG_UNKNOWN = 0,
    ANDROID_LOG_DEFAULT,
    ANDROID_LOG_VERBOSE,
    ANDROID_LOG_DEBUG,
    ANDROID_LOG_INFO,
    ANDROID_LOG_WARN,
    ANDROID_LOG_ERROR,
    ANDROID_LOG_FATAL,
    ANDROID_LOG_SILENT,
} android_LogPriority;

static inline int ns_log_floor(void) {
    static int floor = -1;
    if (floor < 0) {
        const char *e = getenv("NEURALSCALE_LOG");
        int level = (e && *e) ? atoi(e) : 1;
        floor = level <= 0 ? ANDROID_LOG_ERROR
              : level == 1 ? ANDROID_LOG_WARN
              : level == 2 ? ANDROID_LOG_INFO
              : ANDROID_LOG_VERBOSE;
    }
    return floor;
}

__attribute__((format(printf, 3, 4)))
static inline int __android_log_print(int prio, const char *tag, const char *fmt, ...) {
    if (prio < ns_log_floor()) return 0;
    static const char letters[] = "??VDIWEF";
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    return fprintf(stderr, "neuralscale: %c/%s: %s\n",
                   letters[prio >= 0 && prio <= ANDROID_LOG_FATAL ? prio : 0], tag ? tag : "", line);
}

#ifdef __cplusplus
}
#endif
