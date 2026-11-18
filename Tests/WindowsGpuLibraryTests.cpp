#include <windows.h>
#include <filesystem>
#include <iostream>
int main(int argc,char** argv)
{
    if(argc!=3)return 1;
    wchar_t previous[32768]{};
    GetEnvironmentVariableW(L"PATH",previous,32768);
    const auto dependency=std::filesystem::absolute(argv[2]).wstring();
    const auto search=dependency+L";"+previous;
    SetEnvironmentVariableW(L"PATH",search.c_str());
    const auto path=std::filesystem::absolute(argv[1]).wstring();
    auto client=LoadLibraryExW(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if(!client){std::cerr<<"Cannot load test module: "<<GetLastError()<<'\n';return 1;}
    auto run=reinterpret_cast<int(*)()>(GetProcAddress(client,"dereverbLoadGpuProbe"));
    const bool passed=run && run()==3060;
    FreeLibrary(client);
    if(!passed){std::cerr<<"GPU runtime not found beside plugin module\n";return 1;}
    std::cout<<"Module-relative GPU DLL discovery with vendor PATH dependency passed\n";
}
