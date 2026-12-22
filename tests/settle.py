#!/usr/bin/env python3
"""Rewrites a recording from record.c so that two builds which do the same work read the same.

Handles are numbered in the order things are made, so making them in another order would change
every line. Here they get names that say what they are instead ("the third 1920x1080 image").
Where the order can't matter, as with things being made, destroyed or described between two
commands, or barriers next to each other, the lines are sorted."""
import hashlib
import re
import sys

name, count = {}, {}


def called(handle, what):
    # the nth of its kind
    count[what] = n = count.get(what, 0) + 1
    name[handle] = f"{what}#{n}"


def barrier2(line):
    # synchronization2's barriers, written like the older ones: a finer way to say the same
    def plain(m):
        def access(a):
            a = int(a, 16)
            return (a & 0xffffffff) | (0x20 if a >> 32 & 3 else 0) | (0x40 if a >> 32 & 4 else 0)

        def stage(s):
            s = int(s, 16)
            return (s & 0xffffffff) | (0x1000 if s >> 32 & 0xf else 0)
        a, b, c, d = m.groups()
        return f"{stage(a):x}/{access(b):x}>{stage(c):x}/{access(d):x}"
    return re.sub(r"([0-9a-f]+)/([0-9a-f]+)>([0-9a-f]+)/([0-9a-f]+)", plain, line)


def split(line):
    """One line per barrier or descriptor, since how they're grouped changes nothing."""
    parts = re.findall(r"\[[^]]*\]", line)
    m = re.match(r"CmdPipelineBarrier (\w+)>(\w+) flags 0", line)
    if m:
        s, d = m.groups()
        for p in parts:
            p = re.sub(r" q ffffffff>ffffffff", "", p)
            yield "barrier " + re.sub(r"(\S+) ([0-9a-f]+)>([0-9a-f]+)", rf"\1 {s}/\2>{d}/\3", p, count=1)
    elif line.startswith("CmdPipelineBarrier2 flags 0"):
        for p in parts:
            yield "barrier " + barrier2(p)
    elif line.startswith("AllocateDescriptorSets"):
        for p in re.findall(r"t\d+:", line):
            yield "Allocate " + p[:-1]
    elif line.startswith("UpdateDescriptorSets"):
        for p in parts:
            yield "descriptor " + p
    else:
        yield line


def rename(line):
    return re.sub(r"\b([a-z])(\d+)\b", lambda m: name.get(m[0], m[0]), line)


def main():
    out, apart = [], {}

    def flush():
        for k in sorted(apart):
            out.extend(sorted(apart.pop(k)))

    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        what = re.match(r"\w*", line)[0]
        # memory comes and goes with what it's for, whose size is in its name
        if what in ("AllocateMemory", "BindBufferMemory", "BindImageMemory", "MapMemory", "UnmapMemory", "vkFreeMemory", "GetBufferDeviceAddress",
                    # and how big a descriptor pool is
                    "CreateDescriptorPool", "vkDestroyDescriptorPool",
                    # what a device is created with is for the validation layers to check
                    "CreateDevice"):
            continue
        made = re.match(r"(?:Create|New)\w+ ([a-z]\d+) ?(.*)", line)
        if made:
            handle, rest = made[1], rename(made[2])
            if what == "CreateImage":
                m = re.search(r"fmt (\d+) (\d+x\d+)x1.* usage (\w+)", rest)
                called(handle, f"image({m[2]} fmt {m[1]} usage {m[3]})")
            elif what == "CreateBuffer":
                m = re.match(r"size (\d+) usage (\w+)", rest)
                called(handle, f"buffer({m[1]} usage {m[2]})")
            elif what in ("CreateEvent", "CreateFence", "CreateQueryPool"):
                called(handle, what[6:])
            elif what == "CreateImageView":
                name[handle] = "view of " + re.sub(r" (type 1|swz 0*|range)(?= )", "", rest[3:])
            else:
                if what == "CreateSampler":
                    # every image here has one mip level, so how to pick one doesn't matter
                    rest = re.sub(r"^(.{24}).{8}(.{24}).*", r"\1\2", rest)
                name[handle] = f"{what[6:]}<{hashlib.sha1(rest.encode()).hexdigest()[:8]}>"
                rest += " = " + name[handle]
            line = f"{what} {rest}"
        if what == "CreateComputePipeline":
            m = re.match(r"CreateComputePipeline (e\d+) (.*)", line)
            if m:
                name[m[1]] = f"Pipeline({rename(m[2])})"
                line = f"{what} {m[2]}"
        if what == "AllocateDescriptorSets":
            for handle, layout in re.findall(r"(t\d+):(l\d+)", line):
                called(handle, f"set({name[layout]})")
        for one in split(line):
            one = rename(one)
            head = one.split(" ")[0]
            if head.startswith(("Create", "Allocate")):
                apart.setdefault("1 made", []).append(one)
            elif head.startswith("vkDestroy"):
                apart.setdefault("3 ended", []).append(one)
            elif head in ("descriptor", "GetDescriptorEXT", "GetQueryPoolResults", "SetEvent", "ResetEvent"):
                apart.setdefault("2 described", []).append(one)
            elif head == "barrier":
                apart.setdefault("4 barrier", []).append(one)
            else:
                flush()
                out.append(one)
    flush()
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


main()
