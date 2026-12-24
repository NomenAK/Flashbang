#pragma once
// Stored ZIP or legacy manifest + tensor tree, read with positional IO; fbref maps them instead.
// `data` is set only for a mapped tensor or one read whole into host memory (load_host).
#include "../src/std.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "../src/common.h"
#include "fileio.h"
#include <memory>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "zip.h"

namespace fbr {

struct Tensor {
    string name, path;
    fb::Type type = fb::T_F32;
    int64_t ne[4] = { 1, 1, 1, 1 };   // elements per row, rows, planes, ..
    const uint8_t* data = nullptr;    // mapped or in host memory (else null)
    size_t size = 0, offset = 0;      // bytes, start in the backing file
    shared_ptr<fio::File> f;
    shared_ptr<const uint8_t> mapping;
    // a tensor stored as several archive entries (whole rows each, as tool/model_zip.py splits those over 4 GiB):
    // each part's start in the file and bytes (offset: the first's); mapped, base is the archive's mapping and data null
    vector<pair<size_t, size_t>> parts;
    const uint8_t* base = nullptr;

    // where byte off of the tensor is in the file (a row never spans two parts)
    size_t pos(size_t off) const {
        for (auto& [o, n] : parts) {
            if (off < n)
                return o + off;
            off -= n;
        }
        return offset + off;
    }

    bool read(size_t off, size_t n, void* dst) const {
        if (off > size || n > size - off)
            return false;

        if (parts.empty())
            return f->read(offset + off, n, dst);

        for (auto& [o, k] : parts) {   // each part's share of the range
            if (off >= k) {
                off -= k;
                continue;
            }

            const size_t m = std::min(n, k - off);
            if (!f->read(o + off, m, dst))
                return false;

            dst = (uint8_t*)dst + m;
            n -= m;
            off = 0;
            if (!n)
                break;
        }
        return true;
    }

    // bytes per row
    size_t nb1() const { return (size_t)(ne[0] / fb::kTypes[type].block) * fb::kTypes[type].bytes; }

    const uint8_t* row(int64_t i) const { return data ? data + i * nb1() : base + pos(i * nb1()); }

    const float* f32() const {
        if (type != fb::T_F32) {
            fprintf(stderr, "%s: not f32\n", name.c_str());
            exit(1);
        }

        return (const float*)data;
    }
};

inline fb::Type type_from_ext(const string& e) {
    if (e == "fp32")
        return fb::T_F32;

    if (e == "fp16")
        return fb::T_F16;

    for (int t = 0; t < fb::T_COUNT; t++)
        if (_stricmp(e.c_str(), fb::kTypes[t].name) == 0)
            return (fb::Type)t;
    fprintf(stderr, "unknown tensor type %s\n", e.c_str());
    exit(1);
}

inline const uint8_t* map_file(const string& path, size_t& size) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return nullptr;

    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    size = (size_t)sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* p = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (m)
        CloseHandle(m);
    CloseHandle(f);
    return (const uint8_t*)p;
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return nullptr;

    struct stat st;
    fstat(fd, &st);
    size = (size_t)st.st_size;
    void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? nullptr : (const uint8_t*)p;
#endif
}

struct Model {
    string root;                                // tree folder or archive filename
    unordered_map<string, vector<string>> hp;   // hyperparameters
    unordered_map<string, Tensor> t;
    vector<vector<uint8_t>> host;   // tensors read into host memory
    unordered_map<string, shared_ptr<Zip>> archives;
    shared_ptr<Zip> zip;

    // a GGUF in place (for development, before packaging): its shards (<name>-00001-of-0000N.gguf .. beside the first),
    // their tensors at their offsets, the numeric metadata as hyperparameters. Its parts are GGUFs beside it (model_part); no assets
    bool load_gguf(const string& first, bool direct) {
        static const char* names[] = { "f32",    "f16",   "q4_0",    "q4_1",    nullptr, nullptr, "q5_0",   "q5_1",  "q8_0",   "q8_1",
                                       "q2_K",   "q3_K",  "q4_K",    "q5_K",    "q6_K",  "q8_K",  "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s",
                                       "iq4_nl", "iq3_s", "iq2_s",   "iq4_xs",  nullptr, nullptr, nullptr,  nullptr, nullptr, "iq1_m",
                                       "bf16",   nullptr, nullptr,   nullptr,   "tq1_0", "tq2_0", nullptr,  nullptr, nullptr, "mxfp4" };
        vector<string> paths{ first };
        const size_t at = first.rfind("-00001-of-");
        if (at != string::npos) {
            const int n = atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; i++) {
                char part[32];
                snprintf(part, sizeof part, "-%05d-of-%05d.gguf", i, n);
                paths.push_back(first.substr(0, at) + part);
            }
        }

        root = first;
        for (const string& p : paths) {
            auto f = make_shared<fio::File>();
            if (!f->init(p, direct))
                return false;

            std::ifstream in(p, std::ios::binary);
            auto u32 = [&] { uint32_t v = 0; in.read((char*)&v, 4); return v; };
            auto u64 = [&] { uint64_t v = 0; in.read((char*)&v, 8); return v; };
            auto str = [&] { string s(u64(), '\0'); in.read(s.data(), s.size()); return s; };
            function<void(uint32_t, vector<string>*)> value = [&](uint32_t t, vector<string>* out) {
                static const int sizes[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
                if (t == 8) {   // a string
                    str();
                } else if (t == 9) {   // an array
                    const uint32_t et = u32();
                    for (uint64_t i = 0, n = u64(); i < n; i++)
                        value(et, out);
                } else {
                    uint8_t b[8] = {};
                    in.read((char*)b, t < 13 ? sizes[t] : 0);
                    double v = 0;
                    switch (t) {
                    case 0: v = b[0]; break;
                    case 1: v = (int8_t)b[0]; break;
                    case 2: v = *(uint16_t*)b; break;
                    case 3: v = *(int16_t*)b; break;
                    case 4: v = *(uint32_t*)b; break;
                    case 5: v = *(int32_t*)b; break;
                    case 6: v = *(float*)b; break;
                    case 7: v = b[0]; break;
                    case 10: if (out) out->push_back(to_string(*(uint64_t*)b)); return;
                    case 11: if (out) out->push_back(to_string(*(int64_t*)b)); return;
                    case 12: v = *(double*)b; break;
                    }
                    if (out) {
                        char s[40];
                        snprintf(s, sizeof s, t == 6 || t == 12 ? "%.9g" : "%.0f", v);
                        out->push_back(s);
                    }
                }
            };

            if (u32() != 0x46554747)   // "GGUF"
                return false;
            u32();
            const uint64_t nt = u64(), nkv = u64();
            size_t align = 32;
            for (uint64_t i = 0; i < nkv; i++) {
                const string k = str();
                const uint32_t t = u32();
                vector<string> v;
                value(t, &v);
                if (!v.empty() && !k.starts_with("tokenizer.") && !k.starts_with("split."))
                    hp[k] = std::move(v);
                if (k == "general.alignment")
                    align = (size_t)std::stoll(hp[k][0]);
            }

            vector<Tensor> ts;
            for (uint64_t i = 0; i < nt; i++) {
                Tensor x;
                x.name = str();
                const uint32_t nd = u32();
                for (uint32_t d = 0; d < nd; d++)
                    x.ne[std::min<uint32_t>(d, 3)] *= (int64_t)u64();
                const uint32_t ty = u32();
                if (ty >= sizeof names / sizeof *names || !names[ty]) {
                    fprintf(stderr, "%s: unknown GGUF type %u of %s\n", p.c_str(), ty, x.name.c_str());
                    return false;
                }

                x.type = type_from_ext(names[ty]);
                x.offset = (size_t)u64();
                ts.push_back(x);
            }

            const size_t data = ((size_t)in.tellg() + align - 1) / align * align;
            for (Tensor& x : ts) {
                x.offset += data;
                x.size = x.nb1() * x.ne[1] * x.ne[2] * x.ne[3];
                x.f = f;
                x.path = p;
                t[x.name] = x;
            }
        }

        return true;
    }

    // map: memory-map every tensor (fbref); else files opened on first read, direct: bypassing the OS file cache
    bool load(const string& manifest, bool map = false, bool direct = false) {
        heap::Scope scope(heap::Model);
        if (manifest.ends_with(".gguf"))
            return load_gguf(manifest, direct);
        const size_t sep = manifest.find('#');
        const string path = manifest.substr(0, sep);
        zip.reset();
        string text;
        if (zipped(path)) {
            auto& z = archives[path];
            if (!z) {
                auto next = make_shared<Zip>();
                if (!next->load(path, direct)) {
                    fprintf(stderr, "cannot read stored ZIP %s\n", path.c_str());
                    return false;
                }

                z = next;
            }

            zip = z;
            root = path;
            vector<uint8_t> b;
            if (!zip->read(sep == string::npos ? "manifest.txt" : manifest.substr(sep + 1), b))
                return false;

            text.assign(b.begin(), b.end());
            if (map && !zip->data) {
                size_t size = 0;
                const auto* p = map_file(path, size);
                if (!p)
                    return false;

                zip->data = shared_ptr<const uint8_t>(p, [size](const uint8_t* q) {
#ifdef _WIN32
                    UnmapViewOfFile(q);
#else
                    munmap((void*)q, size);
#endif
                });
            }
        } else {
            std::ifstream f(manifest);
            if (!f)
                return false;

            text.assign(std::istreambuf_iterator<char>(f), {});
        }

        std::istringstream in(text);
        for (string line; std::getline(in, line);) {
            std::istringstream s(line);
            string kind, key;
            s >> kind >> key;
            if (kind == "root") {
                if (!zip)
                    root = key;
            } else if (kind == "hp") {
                for (string v; s >> v;)
                    hp[key].push_back(v);
            } else if (kind == "t") {   // t <name> <type> <ne ...> <file> (a tensor in parts: <file>+<file>+..)
                Tensor x;
                x.name = key;
                vector<string> f;
                for (string v; s >> v;)
                    f.push_back(v);
                if (f.size() < 3 || f.size() > 6)
                    return false;

                x.type = type_from_ext(f[0]);
                for (size_t i = 1; i + 1 < f.size() && i <= 4; i++)
                    x.ne[i - 1] = std::stoll(f[i]);
                x.path = root + (zip ? "#" : "/") + f.back();
                if (zip) {
                    std::istringstream names(f.back());
                    for (string e; std::getline(names, e, '+');) {
                        auto it = zip->entries.find(e);
                        if (it == zip->entries.end())
                            return false;

                        x.parts.push_back({ it->second.off, it->second.size });
                        x.size += it->second.size;
                    }
                    x.f = zip->file;
                    x.offset = x.parts[0].first;
                    if (x.parts.size() == 1)
                        x.parts.clear();
                    if (map && x.parts.empty())
                        x.data = zip->data.get() + x.offset;
                    else if (map)
                        x.base = zip->data.get();
                } else {
                    x.f = make_shared<fio::File>();
                    if (map ? !(x.data = map_file(x.path, x.size)) : !x.f->init(x.path, direct)) {
                        fprintf(stderr, "cannot open %s\n", x.path.c_str());
                        return false;
                    }

                    if (!map)
                        x.size = x.f->size;
                    else
                        x.mapping = shared_ptr<const uint8_t>(x.data, [size = x.size](const uint8_t* p) {
#ifdef _WIN32
                            UnmapViewOfFile(p);
#else
                        munmap((void*)p, size);
#endif
                        });
                }

                size_t expected = x.nb1();
                for (int i = 1; i < 4; i++) {
                    if (x.ne[i] <= 0 || expected > SIZE_MAX / x.ne[i])
                        return false;

                    expected *= x.ne[i];
                }

                if (x.ne[0] <= 0 || x.ne[0] % fb::kTypes[x.type].block || expected != x.size)
                    return false;

                for (auto& [o, n] : x.parts)
                    if (n % x.nb1())
                        return false;

                t[key] = x;
            }
        }

        return true;
    }

    bool asset(const string& name, vector<uint8_t>& out) const {
        if (zip)
            return zip->read(name, out);

        std::ifstream f(root + "/" + name, std::ios::binary);
        if (!f)
            return false;

        out.assign(std::istreambuf_iterator<char>(f), {});
        return true;
    }

    const Tensor& get(const string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            fprintf(stderr, "missing tensor %s\n", n.c_str());
            exit(1);
        }

        return it->second;
    }

    const Tensor* find(const string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }

    // the whole tensor into host memory (the token embeddings: the CPU gathers rows of it every step)
    void load_host(const string& n) {
        heap::Scope scope(heap::Embeddings);
        Tensor& x = t.at(n);
        if (x.data)
            return;

        host.emplace_back(x.size);
        fio::mem_local(host.back().data(), x.size);
        if (!x.read(0, x.size, host.back().data())) {
            fprintf(stderr, "cannot read %s\n", x.path.c_str());
            exit(1);
        }

        x.data = host.back().data();
    }

    // hyperparameter k's value i, as an integer or a float
    int64_t hpi(const string& k, int i = 0) const { return std::stoll(hp.at(k).at(i)); }
    double hpf(const string& k, int i = 0) const { return std::stod(hp.at(k).at(i)); }
};

}
