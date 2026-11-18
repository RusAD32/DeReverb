// Optional CUPTI activity collector for the standalone Linux benchmark.
// Build as a shared library and LD_PRELOAD it only into the profiling process.
#include <cupti.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
struct Entry {uint64_t calls=0,ns=0,bytes=0;};
std::mutex mutex;
std::map<std::pair<std::string,std::string>,Entry> entries;
size_t dropped=0;bool callbackFailed=false;
constexpr CUpti_ActivityKind kinds[]{CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_RUNTIME,CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_MEMSET};
void check(CUptiResult code){if(code!=CUPTI_SUCCESS){const char* message=nullptr;cuptiGetResultString(code,&message);throw std::runtime_error(message?message:"CUPTI failure");}}
void add(const char* category,const std::string& name,uint64_t begin,uint64_t end,uint64_t bytes=0){
 if(end<begin)return;auto& e=entries[{category,name}];++e.calls;e.ns+=end-begin;e.bytes+=bytes;
}
void CUPTIAPI requested(uint8_t** buffer,size_t* size,size_t* records){*size=4*1024*1024;*records=0;*buffer=static_cast<uint8_t*>(std::aligned_alloc(8,*size));}
void CUPTIAPI completed(CUcontext context,uint32_t stream,uint8_t* buffer,size_t,size_t valid){
 try {
  std::lock_guard lock(mutex);CUpti_Activity* record=nullptr;
  while(cuptiActivityGetNextRecord(buffer,valid,&record)==CUPTI_SUCCESS){
   if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL){auto* e=reinterpret_cast<CUpti_ActivityKernel9*>(record);add("gpu_kernel",e->name?e->name:"?",e->start,e->end);}
   else if(record->kind==CUPTI_ACTIVITY_KIND_MEMCPY){auto* e=reinterpret_cast<CUpti_ActivityMemcpy6*>(record);add("gpu_memcpy",std::to_string(e->copyKind),e->start,e->end,e->bytes);}
   else if(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME||record->kind==CUPTI_ACTIVITY_KIND_DRIVER){auto* e=reinterpret_cast<CUpti_ActivityAPI*>(record);const char* name=nullptr;
    cuptiGetCallbackName(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME?CUPTI_CB_DOMAIN_RUNTIME_API:CUPTI_CB_DOMAIN_DRIVER_API,e->cbid,&name);
    add(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME?"runtime_api":"driver_api",name?name:std::to_string(e->cbid),e->start,e->end);}
  }
  size_t count=0;if(cuptiActivityGetNumDroppedRecords(context,stream,&count)==CUPTI_SUCCESS)dropped+=count;
 }catch(...){callbackFailed=true;}
 std::free(buffer);
}
}
extern "C" void dereverb_trace_begin(){
 check(cuptiActivityRegisterCallbacks(requested,completed));for(auto kind:kinds)check(cuptiActivityEnable(kind));
}
extern "C" void dereverb_trace_end(){
 check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));for(auto kind:kinds)check(cuptiActivityDisable(kind));
 check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
 const auto* path=std::getenv("DEREVERB_CUPTI_OUTPUT");if(!path)throw std::runtime_error("Set DEREVERB_CUPTI_OUTPUT");
 {std::lock_guard lock(mutex);std::ofstream out(path);out<<std::setprecision(12)<<"{\"dropped_records\":"<<dropped<<",\"callback_failed\":"<<(callbackFailed?"true":"false")<<",\"events\":[";
 bool first=true;for(const auto& [key,e]:entries){if(!first)out<<",";first=false;out<<"{\"category\":"<<std::quoted(key.first)<<",\"name\":"<<std::quoted(key.second)<<",\"calls\":"<<e.calls<<",\"ms\":"<<e.ns/1.e6<<",\"bytes\":"<<e.bytes<<"}";}out<<"]}\n";}
 check(cuptiFinalize());
}
