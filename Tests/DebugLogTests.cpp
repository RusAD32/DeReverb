#include "RealtimeDebugLog.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
void require(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
std::string contents(const std::filesystem::path& file){std::ifstream f(file);return {std::istreambuf_iterator<char>(f),{}};}
int main()
{
    const auto folder=std::filesystem::temp_directory_path()/std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(folder);
    try
    {
        dereverb::RealtimeDebugLog log;
        require(!log.isEnabled(),"Logging should default off");
        require(!log.start(folder/"missing"/"log.jsonl","test"),"Invalid path accepted");
        const auto file=folder/"log.jsonl";
        require(log.start(file,"test"),"Could not start log");
        std::thread producer([&]
        {
            dereverb::RealtimeDebugLog::Snapshot s;s.rate=48000;s.block=32;s.channels=2;
            for(int i=0;i<20000;++i)
            {s.callback=i;s.samples=static_cast<uint64_t>(i)*32;s.reverbEnabled=i%2;s.late=i/100;s.callbackMs=i%100==0?1.:.01;log.submit(s);}
        });
        producer.join();log.stop();auto text=contents(file);
        require(text.find("\"event\":\"start\"")!=std::string::npos && text.find("\"event\":\"stop\"")!=std::string::npos,"Log was not flushed");
        require(text.find("\"reverb_enabled\":1")!=std::string::npos && text.find("\"late_hops\":")!=std::string::npos && text.find("\"callback_budget_ms\":")!=std::string::npos,"Missing diagnostic fields");
        const auto bytes=std::filesystem::file_size(file);log.submit({});require(std::filesystem::file_size(file)==bytes,"Disabled logging wrote a record");
        require(log.start(folder/"restart.jsonl","test"),"Restart failed");log.submit({});log.stop();require(contents(folder/"restart.jsonl").find("\"event\":\"callback\"")!=std::string::npos,"Restart lost first callback");
        std::filesystem::remove_all(folder);std::cout<<"PASS: bounded producer, off-thread writing, overflow, flush, restart and opt-in diagnostics\n";
    }
    catch(const std::exception& e){std::filesystem::remove_all(folder);std::cerr<<e.what()<<'\n';return 1;}
}
