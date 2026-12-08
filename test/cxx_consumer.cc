// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// A C++11 consumer: jb.h must compile as C++ and link with C linkage.
#include <jb.h>

#include <cstdio>
#include <cstring>

int main() {
    jb_abi_info info;
    std::memset(&info, 0, sizeof info);
    info.struct_size = sizeof info;
    if (jb_get_abi_info(&info) != JB_OK || info.api_version != JB_API_VERSION)
        return 1;
    jb_model *model = nullptr;
    if (jb_model_load(nullptr, &model) == JB_OK || model)
        return 1;
    std::printf("C++ consumer: jev-bush %s, %s\n", jb_version(), jb_status_string(JB_OK));
    return 0;
}
