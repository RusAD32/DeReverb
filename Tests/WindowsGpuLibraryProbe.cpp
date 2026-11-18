extern "C" __declspec(dllimport) int dereverbGpuDependency();
extern "C" __declspec(dllexport) int dereverbGpuProbe(){return dereverbGpuDependency();}
