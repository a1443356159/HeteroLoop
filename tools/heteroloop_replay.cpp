#include "runtime/replay.h"
#include <fstream>
#include <iostream>
#include <filesystem>
#include <algorithm>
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
        heteroloop::Json::Object overrides;
        std::vector<std::string> configs;
        double tool_window=-1;
        const auto schema=heteroloop::PolicyConfig{}.ToJson();
        for(size_t i=1;i<args.size();++i){
            const auto a=args[i];
            if(a=="--matrix"){matrix=true;continue;}
            if(a=="--help"){
                std::cout<<"heteroloop_replay [--matrix] [--config FILE] [--trace A|B|C] [--ablation B0..B5] [--load Idle|Steady-FG|Burst-FG] [--profile FILE] [--output JSONL] [--tool-window-ms N]\n";
                std::cout<<"Precedence: V1 defaults < B arm < JSON files < CLI; flags accept 0/1 or true/false.\n";
                for(const auto & e:schema.object()){auto key=e.first;std::replace(key.begin(),key.end(),'_','-');std::cout<<"  --"<<key<<" (V1 default "<<e.second.Dump()<<")\n";}
                return 0;
            }
            if(i+1==args.size())throw std::invalid_argument("missing option value");
            const auto v=args[++i];
            if(a=="--profile")profile=v;
            else if(a=="--trace")trace=v;
            else if(a=="--load")load=v;
            else if(a=="--output")output=v;
            else if(a=="--config")configs.push_back(v);
            else if(a=="--tool-window-ms"){tool_window=heteroloop::Json::Parse(v).number();if(tool_window<0)throw std::invalid_argument("tool window must be nonnegative");}
            else if(a=="--ablation"){if(v.size()!=2||v[0]!='B'||v[1]<'0'||v[1]>'5')throw std::invalid_argument("ablation");b=unsigned(v[1]-'0');}
            else {
                if(a.rfind("--",0)!=0)throw std::invalid_argument("unknown option "+a);
                auto key=a.substr(2);std::replace(key.begin(),key.end(),'-','_');
                const auto found=schema.object().find(key);
                if(found==schema.object().end())throw std::invalid_argument("unknown option "+a);
                const auto kind=found->second.Dump();
                if(kind=="true"||kind=="false"){
                    if(v!="0"&&v!="1"&&v!="true"&&v!="false")throw std::invalid_argument("boolean values must be 0/1 or true/false");
                    overrides[key]=v=="1"||v=="true";
                }else if(kind.front()=='"')overrides[key]=v;
                else overrides[key]=heteroloop::Json::Parse(v);
            }
        }
        heteroloop::Json::Object file_values;
        for(const auto & path:configs){const auto j=heteroloop::Json::ReadFile(path);for(const auto & e:j.object())file_values[e.first]=e.second;}
        if(matrix){
            for(const auto * key:{"adaptive_depth","demand_admission","resource_admission","hetero_repair","htp_full","profile_only"})
                if(file_values.count(key)||overrides.count(key))throw std::invalid_argument("matrix freezes B0..B5 feature flags; use single-arm overrides");
        }
        auto effective=[&](unsigned arm){auto c=heteroloop::PolicyConfig::Ablation(arm);c.Apply(file_values);c.Apply(overrides);return c;};
        const auto policy=effective(b); // validate before opening/truncating an output file
        auto p=heteroloop::Profile::Load(profile);std::ofstream file;
        if(!output.empty()){file.open(std::filesystem::u8path(output));if(!file)throw std::runtime_error("cannot open telemetry output");}
        heteroloop::TelemetryEmitter telemetry(output.empty()?std::cout:file);
        if(matrix){for(const auto & t:{"A","B","C"})for(const auto & l:{"Idle","Steady-FG","Burst-FG"})for(unsigned arm=0;arm<6;++arm)heteroloop::RunReplay(p,t,arm,l,&telemetry,tool_window,{},effective(arm));}
        else heteroloop::RunReplay(p,trace,b,load,&telemetry,tool_window,{},policy);
        if(!output.empty())std::cout<<"Wrote "<<(matrix?54:1)<<" host simulation summaries to "<<output<<'\n';
        return 0;
    }catch(const std::exception & e){std::cerr<<"heteroloop_replay: "<<e.what()<<'\n';return 1;}
}
