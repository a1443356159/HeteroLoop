#include "runtime/replay.h"
#include "runtime/cli_config.h"
#include <filesystem>
#include <fstream>
#include <iostream>
int main(int argc,char ** argv) {
    try {
        const auto c=heteroloop::ParseCli(heteroloop::CommandLineUtf8(argc,argv),heteroloop::CliTarget::Replay);
        if(c.help){std::cout<<heteroloop::CliHelp(heteroloop::CliTarget::Replay);return 0;}
        const auto p=heteroloop::Profile::Load(c.profile);std::ofstream file;
        if(p.layout().segmented())throw std::invalid_argument("replay traces require Ouro geometry");
        if(!c.output.empty()){file.open(std::filesystem::u8path(c.output));if(!file)throw std::runtime_error("cannot open telemetry output");}
        heteroloop::TelemetryEmitter telemetry(c.output.empty()?std::cout:file);
        if(c.matrix){for(const auto & t:{"A","B","C"})for(const auto & l:{"Idle","Steady-FG","Burst-FG"})for(unsigned b=0;b<6;++b)heteroloop::RunReplay(p,t,b,l,&telemetry,c.tool_window_ms,{},c.Effective(b));}
        else heteroloop::RunReplay(p,c.trace,c.ablation,c.load,&telemetry,c.tool_window_ms,{},c.Effective(c.ablation));
        if(!c.output.empty())std::cout<<"Wrote "<<(c.matrix?54:1)<<" host simulation summaries to "<<c.output<<'\n';
        return 0;
    }catch(const std::exception & e){std::cerr<<"heteroloop_replay: "<<e.what()<<'\n';return 1;}
}
