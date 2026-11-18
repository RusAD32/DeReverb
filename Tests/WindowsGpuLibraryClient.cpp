#include "WindowsGpuLibrary.h"
extern "C" __declspec(dllexport) int dereverbLoadGpuProbe()
{
    auto library=dereverb::loadOptionalGpuLibrary(L"DeReverbGpuLibraryProbe.dll");
    if(!library)return 0;
    auto probe=reinterpret_cast<int(*)()>(GetProcAddress(library,"dereverbGpuProbe"));
    const auto result=probe?probe():0;
    FreeLibrary(library);return result;
}
