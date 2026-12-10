#include "NewTcnBackend.h"
#include "FastEnhancerModelFactory.h"
#include "GpuProfiling.h"
#include <cstdlib>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include "StreamingEngine.h"
#include <DeReverbFastModel.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock=std::chrono::steady_clock;
using namespace dereverb;
namespace {
constexpr int rate=48000,block=256,hop=512;
#if DEREVERB_LOCAL_MODEL_SET
constexpr bool hasPairedRoomTcn=true;
#else
constexpr bool hasPairedRoomTcn=false;
#endif
double seconds(Clock::duration t){return std::chrono::duration<double>(t).count();}
double cpuSeconds(){
#if defined(_WIN32)
 FILETIME created{},exited{},kernel{},user{};
 if(!GetProcessTimes(GetCurrentProcess(),&created,&exited,&kernel,&user))throw std::runtime_error("GetProcessTimes failed");
 auto seconds=[](FILETIME t){ULARGE_INTEGER value{};value.LowPart=t.dwLowDateTime;value.HighPart=t.dwHighDateTime;return value.QuadPart/1.e7;};
 return seconds(kernel)+seconds(user);
#else
 return static_cast<double>(std::clock())/CLOCKS_PER_SEC;
#endif
}
double percentile(std::vector<double> values,double q){std::sort(values.begin(),values.end());return values[static_cast<size_t>((values.size()-1)*q)];}
struct Model {
 char label;
 explicit Model(char value):label(value){}
 FastEnhancerFactory factory(bool ov,GpuProvider gpu=GpuProvider::none,TcnGpuOptions options={},bool folded=false)const{
#if DEREVERB_LOCAL_MODEL_SET
  const auto index=label=='A'?2:label=='C'?1:0;
  if(gpu!=GpuProvider::none)return makeEmbeddedGpuTcnFactory(index,gpu,1,{},std::move(options),folded);
  const auto model=embeddedModel(index);
  return makeNewTcnFactory(model.data,model.bytes,ov,model.name,512,model.hidden,1,{},
                           GpuProvider::none,{},{},model.layout);
#else
  const bool mel=label=='A';
  if(gpu!=GpuProvider::none)return makeEmbeddedGpuTcnFactory(mel?1:0,gpu,1,{},std::move(options),folded);
  const auto* data=mel?DeReverbFastModel::mel_95000_onnx:DeReverbFastModel::tcn_118000_onnx;
  const auto size=static_cast<size_t>(mel?DeReverbFastModel::mel_95000_onnxSize:DeReverbFastModel::tcn_118000_onnxSize);
  return makeNewTcnFactory(data,size,ov,"benchmark",512,mel?48:384,1,{},GpuProvider::none,{},{},
                           mel?SpectrumLayout::mel:SpectrumLayout::plainTcn);
#endif
 }
};
std::vector<float> signal(){
 std::vector<float> result(rate*2);unsigned state=19;
 for(size_t i=0;i<result.size();++i){state=state*1664525u+1013904223u;const float noise=(static_cast<float>(state>>8)/8388608.f-1.f)*.01f;
  const auto t=static_cast<double>(i)/rate;
  result[i]=static_cast<float>(.07*std::sin(2*3.141592653589793*137*t)+.04*std::sin(2*3.141592653589793*421*t)+.02*std::sin(2*3.141592653589793*2531*t))+noise;}
 return result;
}
void micro(char label,const std::string& device,int repeat){
 Model model(label);std::shared_ptr<GpuController> control;
 std::unique_ptr<EnhancementBackend> backend;
 if(device=="cuda_wrapper" || device=="cuda_stock_wrapper") {
  TcnGpuOptions options;options.cudaBlockingWait=device=="cuda_wrapper";
  control=std::make_shared<GpuController>(GpuProvider::cuda);
  backend=makeGpuSwitchingBackend(model.factory(true)(),[model,options]{return model.factory(false,GpuProvider::cuda,options)();},control);
  control->setEnabled(true);while(control->isLoading())std::this_thread::sleep_for(std::chrono::milliseconds(5));
  if(control->hasFailed())throw std::runtime_error(control->status());
 } else {
  const bool cuda=device.rfind("cuda",0)==0,trt=device.rfind("tensorrt",0)==0,coreml=device.rfind("coreml",0)==0;TcnGpuOptions options;
  options.residentState=device!="cuda_legacy" && device!="cuda_folded";
  options.cudaBlockingWait=device!="cuda_stock";
  options.shareCoreMLSession=device=="coreml_shared";options.preparedCoreML=device!="coreml_legacy";
  options.cudaGraph=device=="cuda_graph" || device=="tensorrt_graph";
  if(const auto* path=std::getenv("DEREVERB_TRT_CACHE"))options.engineCachePath=path;
  backend=model.factory(device=="openvino",trt?GpuProvider::tensorRT:cuda?GpuProvider::cuda:coreml?GpuProvider::coreML:GpuProvider::none,
      options,device=="cuda_folded" || device=="cuda_combined")();
 }
 auto samples=signal();std::array<float,hop> output{};std::vector<double> times;times.reserve(600);
 for(int h=0;h<100;++h)backend->processHop(samples.data()+(static_cast<size_t>(h)*hop)%(samples.size()-hop),output.data());
#if defined(DEREVERB_GPU_PROFILING) && !defined(_WIN32)
 const bool profile=std::getenv("DEREVERB_PROFILE")!=nullptr;
 auto traceBegin=reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT,"dereverb_trace_begin"));
 auto traceEnd=reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT,"dereverb_trace_end"));
 if(profile){if(traceBegin)traceBegin();profiling::reset();profiling::enabled.store(true);}
#endif
 const auto start=Clock::now();const auto cpu=cpuSeconds();
 constexpr int hops=562;
 for(int h=0;h<hops;++h){const auto tick=Clock::now();backend->processHop(samples.data()+(static_cast<size_t>(h)*hop)%(samples.size()-hop),output.data());times.push_back(seconds(Clock::now()-tick)*1000);}
 const auto wall=seconds(Clock::now()-start);const auto usedCpu=cpuSeconds()-cpu;const auto audio=hops*hop/static_cast<double>(rate);
#if defined(DEREVERB_GPU_PROFILING) && !defined(_WIN32)
 if(profile){profiling::enabled.store(false);if(traceEnd)traceEnd();}
#endif
 std::cout<<"{\"kind\":\"micro\",\"model\":\""<<label<<"\",\"device\":\""<<device<<"\",\"repeat\":"<<repeat
 <<",\"audio_s\":"<<audio<<",\"wall_s\":"<<wall<<",\"cpu_s\":"<<usedCpu<<",\"cpu_core_percent\":"<<100*usedCpu/audio
 <<",\"mean_hop_ms\":"<<wall/hops*1000<<",\"p99_hop_ms\":"<<percentile(times,.99)<<",\"max_hop_ms\":"<<*std::max_element(times.begin(),times.end());
#if defined(DEREVERB_GPU_PROFILING) && !defined(_WIN32)
 if(profile){std::cout<<",\"stages\":";profiling::json(std::cout);}
#endif
 std::cout<<"}"<<std::endl;
}
void paced(char label,const std::string& device,int count,bool stereo,int repeat,double duration){
 Model model(label);const bool useGpu=device!="openvino" && device!="ort";
 const auto provider=device.rfind("tensorrt",0)==0?GpuProvider::tensorRT:device.rfind("coreml",0)==0?GpuProvider::coreML:GpuProvider::cuda;
 TcnGpuOptions options;options.shareCoreMLSession=device=="coreml_shared";options.preparedCoreML=device!="coreml_legacy";options.cudaGraph=device=="tensorrt_graph";
 options.cudaBlockingWait=device!="cuda_stock";
 if(const auto* path=std::getenv("DEREVERB_TRT_CACHE"))options.engineCachePath=path;
 std::vector<std::shared_ptr<GpuController>> controls;std::vector<std::unique_ptr<StreamingEngine>> engines;
 const auto setup=Clock::now();
 for(int i=0;i<count;++i){
  auto control=std::make_shared<GpuController>(provider,options.engineCachePath);controls.push_back(control);
  auto cpu=model.factory(device!="ort");
  FastEnhancerFactory gpu=[model,provider,options]{return model.factory(false,provider,options)();};
  engines.push_back(std::make_unique<StreamingEngine>([cpu,gpu,control]{return makeGpuSwitchingBackend(cpu(),gpu,control);},2,true,block));
 }
 if(useGpu){for(auto& c:controls)c->setEnabled(true);const auto deadline=Clock::now()+std::chrono::seconds(60);
  for(;;){bool loading=false;for(auto& c:controls){if(c->hasFailed())throw std::runtime_error(c->status());loading=loading||c->isLoading();}
   if(!loading)break;if(Clock::now()>deadline)throw std::runtime_error("GPU setup timeout");std::this_thread::sleep_for(std::chrono::milliseconds(5));}}
 const auto setupMs=seconds(Clock::now()-setup)*1000;
 auto source=signal();std::vector<std::array<float,block>> left(static_cast<size_t>(count)),right(left.size());
 double checksum=0;int64_t position=0;
 auto callback=[&]{for(int i=0;i<count;++i){for(int s=0;s<block;++s){const auto index=static_cast<size_t>(position+s+i*7919)%source.size();left[i][s]=source[index];right[i][s]=source[(index+(stereo?139:0))%source.size()];}
   float* pointers[]{left[i].data(),right[i].data()};engines[i]->process(pointers,block,1.f,1.f,false);
   for(int s=0;s<block;s+=16){if(!std::isfinite(left[i][s])||!std::isfinite(right[i][s]))throw std::runtime_error("Nonfinite engine output");checksum+=std::abs(left[i][s])+std::abs(right[i][s]);}}
  position+=block;};
 const auto period=std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(static_cast<double>(block)/rate));
 auto next=Clock::now();
 for(int i=0;i<2*rate/block;++i){std::this_thread::sleep_until(next);callback();next+=period;}
 std::this_thread::sleep_until(next);
 uint64_t missesBefore=0,dropsBefore=0;for(auto& e:engines){missesBefore+=e->missedDeadlines();dropsBefore+=e->droppedInputs();}
 std::vector<double> callbacks,lateness;const int iterations=static_cast<int>(duration*rate/block);callbacks.reserve(iterations);lateness.reserve(iterations);
 const auto start=Clock::now();next=start;const auto cpu=cpuSeconds();
 for(int i=0;i<iterations;++i){std::this_thread::sleep_until(next);const auto begin=Clock::now();lateness.push_back(std::max(0.,seconds(begin-next)*1000));callback();callbacks.push_back(seconds(Clock::now()-begin)*1000);next+=period;}
 std::this_thread::sleep_until(next);
 const auto wall=seconds(Clock::now()-start);const auto usedCpu=cpuSeconds()-cpu;
 uint64_t misses=0,drops=0;double maxHop=0,workerLoad=0;
 for(auto& e:engines){if(e->hasFailed())throw std::runtime_error(e->error());misses+=e->missedDeadlines();drops+=e->droppedInputs();maxHop=std::max(maxHop,e->maxHopMilliseconds());workerLoad+=e->cpuLoad();}
 for(auto& c:controls)if(useGpu && (!c->isRequested()||c->hasFailed()))throw std::runtime_error(c->status());
 std::cout<<"{\"kind\":\"paced\",\"model\":\""<<label<<"\",\"device\":\""<<device<<"\",\"instances\":"<<count<<",\"layout\":\""<<(stereo?"stereo":"dual_mono")<<"\",\"repeat\":"<<repeat
 <<",\"wall_s\":"<<wall<<",\"cpu_s\":"<<usedCpu<<",\"cpu_core_percent\":"<<100*usedCpu/wall<<",\"misses\":"<<misses-missesBefore<<",\"drops\":"<<drops-dropsBefore
 <<",\"warmup_misses\":"<<missesBefore<<",\"max_hop_including_warmup_ms\":"<<maxHop<<",\"end_worker_load_sum\":"<<workerLoad
 <<",\"callback_p99_ms\":"<<percentile(callbacks,.99)<<",\"callback_max_ms\":"<<*std::max_element(callbacks.begin(),callbacks.end())
 <<",\"host_lateness_p99_ms\":"<<percentile(lateness,.99)<<",\"setup_ms\":"<<setupMs<<",\"latency_samples\":"<<engines.front()->latencySamples()<<",\"checksum\":"<<checksum<<"}"<<std::endl;
}
}
int main(int argc,char**argv){try{
 std::cout<<std::setprecision(9);
 if(argc<5)throw std::runtime_error("Usage: benchmark micro A|B|C openvino|ort|cuda|tensorrt|tensorrt_graph|coreml repeat OR paced A|B|C provider instances stereo(0|1) repeat seconds");
 const std::string label=argv[2],kind=argv[1],device=argv[3];
 if(label!="A" && label!="B" && !(hasPairedRoomTcn && label=="C"))
  throw std::runtime_error("Unknown benchmark model");
 if(kind=="micro")micro(label.front(),device,std::stoi(argv[4]));
 else if(kind=="paced" && argc==8)paced(label.front(),device,std::stoi(argv[4]),std::stoi(argv[5])!=0,std::stoi(argv[6]),std::stod(argv[7]));
 else throw std::runtime_error("Invalid benchmark arguments");
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
