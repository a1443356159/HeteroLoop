#include "runtime/replay.h"
#include <fstream>
#include <iostream>
#include <filesystem>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

int main(int argc,char ** argv){
    try {
        std::vector<std::string> args;
#ifdef _WIN32
        int wide_count=0;
        auto ** wide_args=CommandLineToArgvW(GetCommandLineW(),&wide_count);
        if(!wide_args)throw std::runtime_error("cannot read Unicode command line");
        for(int i=0;i<wide_count;++i){
            const int bytes=WideCharToMultiByte(CP_UTF8,0,wide_args[i],-1,nullptr,0,nullptr,nullptr);
            std::string utf8(size_t(bytes),'\0');
            WideCharToMultiByte(CP_UTF8,0,wide_args[i],-1,utf8.data(),bytes,nullptr,nullptr);
            utf8.pop_back();args.push_back(std::move(utf8));
        }
        LocalFree(wide_args);
        (void)argc;(void)argv;
#else
        for(int i=0;i<argc;++i)args.emplace_back(argv[i]);
#endif
        std::string profile="profiles/plk110_sm8850_ouro14_q4.json",trace="B",load="Idle",output;unsigned b=5;bool matrix=false;
        std::map<std::string,bool> overrides;
        for(size_t i=1;i<args.size();++i){std::string a=args[i];if(a=="--matrix")matrix=true;else if(a=="--help"){std::cout<<"heteroloop_replay [--matrix] [--trace A|B|C] [--ablation B0..B5] [--load Idle|Steady-FG|Burst-FG] [--profile FILE] [--output JSONL]\n";return 0;}else {
            if(i+1==args.size())throw std::invalid_argument("missing option value");const std::string v=args[++i];
            if(a=="--profile")profile=v;else if(a=="--trace")trace=v;else if(a=="--load")load=v;else if(a=="--output")output=v;else if(a=="--ablation"){if(v.size()!=2||v[0]!='B'||v[1]<'0'||v[1]>'5')throw std::invalid_argument("ablation");b=unsigned(v[1]-'0');}
            else if(a=="--adaptive-depth"||a=="--demand-admission"||a=="--resource-admission"||a=="--hetero-repair"||a=="--htp-full"||a=="--profile-only"){if(v!="0"&&v!="1")throw std::invalid_argument("flag values must be 0 or 1");overrides[a]=v=="1";}
            else throw std::invalid_argument("unknown option "+a);
        }}
        auto p=heteroloop::Profile::Load(profile);std::ofstream file;
        if(!output.empty()){file.open(std::filesystem::u8path(output));if(!file)throw std::runtime_error("cannot open telemetry output");}
        heteroloop::TelemetryEmitter telemetry(output.empty()?std::cout:file);
        if(matrix&&!overrides.empty())throw std::invalid_argument("matrix uses frozen flags; run a single arm for flag overrides");
        auto flags=heteroloop::FeatureFlags::Ablation(b);
        for(const auto & entry:overrides){if(entry.first=="--adaptive-depth")flags.adaptive_depth=entry.second;else if(entry.first=="--demand-admission")flags.demand_admission=entry.second;else if(entry.first=="--resource-admission")flags.resource_admission=entry.second;else if(entry.first=="--hetero-repair")flags.hetero_repair=entry.second;else if(entry.first=="--htp-full")flags.htp_full=entry.second;else flags.profile_only=entry.second;}
        if(matrix){for(const auto & t:{"A","B","C"})for(const auto & l:{"Idle","Steady-FG","Burst-FG"})for(unsigned arm=0;arm<6;++arm)heteroloop::RunReplay(p,t,arm,l,&telemetry);}
        else heteroloop::RunReplay(p,trace,b,load,&telemetry,-1,flags);
        if(!output.empty())std::cout<<"Wrote "<<(matrix?54:1)<<" host simulation summaries to "<<output<<'\n';
        return 0;
    }catch(const std::exception & e){std::cerr<<"heteroloop_replay: "<<e.what()<<'\n';return 1;}
}
