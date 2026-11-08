#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <delayimp.h>
#include <cstring>
#include <cwchar>

namespace
{
FARPROC WINAPI loadPrivateRuntime (unsigned event, PDelayLoadInfo info)
{
    if (event != dliNotePreLoadLibrary)
        return nullptr;
    const wchar_t* filename = nullptr;
    if (std::strcmp (info->szDll, "onnxruntime.dll") == 0)
        filename = L"onnxruntime.dll";
    else if (std::strcmp (info->szDll, "openvino.dll") == 0)
        filename = L"openvino.dll";
    else
        return nullptr;

    HMODULE module = nullptr;
    if (! GetModuleHandleExW (GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                            | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR> (&loadPrivateRuntime), &module))
        return nullptr;
    wchar_t path[32768] {};
    const auto length = GetModuleFileNameW (module, path, 32768);
    if (length == 0 || length >= 32768)
        return nullptr;
    auto* separator = std::wcsrchr (path, L'\\');
    if (separator == nullptr || (separator - path) + 1 + std::wcslen (filename) >= 32768)
        return nullptr;
    std::wmemcpy (separator + 1, filename, std::wcslen (filename) + 1);
    return reinterpret_cast<FARPROC> (LoadLibraryExW (path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
}
}

extern "C" const PfnDliHook __pfnDliNotifyHook2 = loadPrivateRuntime;
#endif
