// Benchmark-only instrumentation of the retained original DSP image.
// Only the final result of its temporal-mask expression is replaced. Model,
// analysis, queue matching, phase synthesis and final gain bounds are retained.
#include "Engine.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

extern "C" unsigned char deverb_image[];
namespace
{
bool bypass=false;
std::FILE* maskDump=nullptr;
uint64_t rawHash=1469598103934665603ull, frames=0, bins=0, changed=0;
struct Signal { int channels, samples; void* data; void* owner; };
static_assert(sizeof(Signal)==24);
template<class T> T read(const void* p,int at)
{ T v; std::memcpy(&v,static_cast<const unsigned char*>(p)+at,sizeof(v)); return v; }
void hash(const void* ptr,std::size_t count)
{
    auto p=static_cast<const unsigned char*>(ptr);
    for(std::size_t i=0;i<count;++i) { rawHash^=p[i]; rawHash*=1099511628211ull; }
}
const float* channel(const Signal* s,int ch)
{ return read<float*>(s->data,16)+ch*read<int>(s->data,8); }
}

extern "C" void* acon_temporal_ablation(Signal* destination,const Signal* positive,
                                          const Signal* negative,const Signal* raw)
{
    if(raw->channels<1 || raw->channels>8 || raw->samples<1 || raw->samples>65536 || !raw->data || !raw->owner)
        std::abort();
    ++frames; bins+=static_cast<uint64_t>(raw->channels)*raw->samples;
    hash(&raw->channels,8);
    if(maskDump && std::fwrite(&raw->channels,1,8,maskDump)!=8) std::abort();
    for(int ch=0;ch<raw->channels;++ch) hash(channel(raw,ch),raw->samples*sizeof(float));
    if(maskDump)
        for(int ch=0;ch<raw->channels;++ch)
            if(std::fwrite(channel(raw,ch),sizeof(float),raw->samples,maskDump)!=static_cast<std::size_t>(raw->samples)) std::abort();
    if(bypass)
    {
        // Original operator+ returns a shared Signal by sret. Match its strong
        // reference ownership; downstream original code performs normal bounds
        // and releases all Signal temporaries, including this returned result.
        std::memcpy(destination,raw,sizeof(Signal));
        __atomic_fetch_add(reinterpret_cast<int64_t*>(static_cast<unsigned char*>(raw->owner)+8),1,__ATOMIC_SEQ_CST);
        return destination;
    }
    using Add=void*(*)(Signal*,const Signal*,const Signal*);
    auto result=reinterpret_cast<Add>(deverb_image+0x530dd0)(destination,positive,negative);
    for(int ch=0;ch<raw->channels;++ch)
        for(int k=0;k<raw->samples;++k) if(channel(destination,ch)[k]!=channel(raw,ch)[k]) ++changed;
    return result;
}

int main(int argc,char** argv)
{
    if(argc<6) { std::fprintf(stderr,"usage: render input.f32 output.f32 rate block bypass [index=value ...]\n"); return 2; }
    const double sr=std::atof(argv[3]); const int block=std::atoi(argv[4]); bypass=std::atoi(argv[5])!=0;
    if(sr<8000 || sr>384000 || block<1 || block>65536) return 2;
    auto in=std::fopen(argv[1],"rb"),out=std::fopen(argv[2],"wb");
    if(!in || !out) return 2;
    if(const char* path=std::getenv("ACON_ABLATION_MASK_DUMP"))
    { maskDump=std::fopen(path,"wb"); if(!maskDump) return 2; }
    try
    {
        deverb::Engine engine;
        if(!engine.loadModel("/home/rusad/DeVerberate3Linux/artifacts/shared/DeVerberateDialogue.rna"))
            throw std::runtime_error("Original model failed to load");
        engine.prepare(sr,block,2);
        for(int a=6;a<argc;++a)
        {
            int index=-1;float value=-1;
            if(std::sscanf(argv[a],"%d=%f",&index,&value)!=2 || index<0 || index>=29 || value<0 || value>1) return 2;
            engine.setParameter(index,value);
        }
        std::vector<float> interleaved(block*2),left(block),right(block),a(block),b(block);
        float* inputs[]{left.data(),right.data()},*outputs[]{a.data(),b.data()};
        std::size_t count=0,n;
        while((n=std::fread(interleaved.data(),sizeof(float),block*2,in))>0)
        {
            if(n%2) return 2;
            for(std::size_t i=0;i<n/2;++i) { left[i]=interleaved[2*i]; right[i]=interleaved[2*i+1]; }
            engine.process(inputs,outputs,static_cast<int>(n/2));
            for(std::size_t i=0;i<n/2;++i) { interleaved[2*i]=a[i]; interleaved[2*i+1]=b[i]; }
            if(std::fwrite(interleaved.data(),sizeof(float),n,out)!=n) return 2;
            count+=n/2;
        }
        std::printf("{\"latency\":%d,\"samples\":%zu,\"bypass\":%s,\"mask_frames\":%llu,\"mask_bins\":%llu,\"raw_mask_hash\":\"%016llx\",\"changed_bins\":%llu}\n",
            engine.latencySamples(),count,bypass?"true":"false",static_cast<unsigned long long>(frames),
            static_cast<unsigned long long>(bins),static_cast<unsigned long long>(rawHash),static_cast<unsigned long long>(changed));
    }
    catch(const std::exception& e) { std::fprintf(stderr,"ablation exception: %s\n",e.what()); return 3; }
    if(maskDump) std::fclose(maskDump);
    std::fclose(in);std::fclose(out);return 0;
}
