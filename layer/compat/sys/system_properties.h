// Linux stand-in for Android's <sys/system_properties.h>. The layer only reads the SoC name
// properties, and on Linux the kernel's SoC driver gives the same name in
// /sys/devices/soc0/machine ("SM8550" on a Retroid Pocket 6).
#pragma once

#include <stdio.h>
#include <string.h>

#define PROP_VALUE_MAX 92

static inline int __system_property_get(const char *name, char *value) {
    value[0] = '\0';
    if (strcmp(name, "ro.soc.model") != 0) return 0;
    FILE *f = fopen("/sys/devices/soc0/machine", "r");
    if (!f) return 0;
    if (!fgets(value, PROP_VALUE_MAX, f)) value[0] = '\0';
    fclose(f);
    value[strcspn(value, "\r\n")] = '\0';
    return (int)strlen(value);
}
