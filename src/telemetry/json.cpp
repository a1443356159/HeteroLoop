#include "telemetry/json.h"
#include <cmath>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace heteroloop {
const Json & Json::at(const std::string & k) const {return object().at(k);}
const Json::Object & Json::object() const {return std::get<Object>(value_);}
const Json::Array & Json::array() const {return std::get<Array>(value_);}
double Json::number() const {return std::get<double>(value_);}
bool Json::boolean() const {return std::get<bool>(value_);}
const std::string & Json::string() const {return std::get<std::string>(value_);}
static std::string quote(const std::string & s) {
    std::ostringstream o;o<<'"';
    for(unsigned char c:s) {
        switch(c) {
        case '"':o<<"\\\"";break;case '\\':o<<"\\\\";break;case '\n':o<<"\\n";break;
        case '\r':o<<"\\r";break;case '\t':o<<"\\t";break;
        default:if(c<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<unsigned(c)<<std::dec;else o<<c;
        }
    }
    o<<'"';return o.str();
}
std::string Json::Dump() const {
    if(std::holds_alternative<std::nullptr_t>(value_))return "null";
    if(std::holds_alternative<bool>(value_))return boolean()?"true":"false";
    if(std::holds_alternative<double>(value_)) {
        if(!std::isfinite(number()))throw std::invalid_argument("nonfinite JSON");
        std::ostringstream o;o<<std::setprecision(15)<<number();return o.str();
    }
    if(std::holds_alternative<std::string>(value_))return quote(string());
    std::string s;bool first=true;
    if(std::holds_alternative<Object>(value_)) {
        s="{";for(const auto & e:object()){if(!first)s+=',';first=false;s+=quote(e.first)+":"+e.second.Dump();}return s+"}";
    }
    s="[";for(const auto & e:array()){if(!first)s+=',';first=false;s+=e.Dump();}return s+"]";
}
namespace {
class Parser {
    const std::string & s;size_t p=0;
    [[noreturn]] void bad() const {throw std::invalid_argument("invalid JSON at "+std::to_string(p));}
    void ws(){while(p<s.size()&&(s[p]==' '||s[p]=='\n'||s[p]=='\r'||s[p]=='\t'))++p;}
    bool take(char c){ws();if(p<s.size()&&s[p]==c){++p;return true;}return false;}
    unsigned hex4(){unsigned u=0;for(int i=0;i<4;++i){if(p>=s.size())bad();char c=s[p++];u*=16;if(c>='0'&&c<='9')u+=c-'0';else if(c>='a'&&c<='f')u+=c-'a'+10;else if(c>='A'&&c<='F')u+=c-'A'+10;else bad();}return u;}
    static void utf8(std::string & t,unsigned u){if(u<128)t+=char(u);else if(u<2048){t+=char(0xc0|(u>>6));t+=char(0x80|(u&63));}else if(u<65536){t+=char(0xe0|(u>>12));t+=char(0x80|((u>>6)&63));t+=char(0x80|(u&63));}else {t+=char(0xf0|(u>>18));t+=char(0x80|((u>>12)&63));t+=char(0x80|((u>>6)&63));t+=char(0x80|(u&63));}}
    std::string str(){
        if(!take('"'))bad();
        std::string t;
        while(p<s.size()) {
            unsigned char c=s[p++];if(c=='"')return t;if(c<32)bad();
            if(c!='\\'){t+=char(c);continue;}
            if(p==s.size())bad();
            char e=s[p++];
            switch(e){case '"':case '\\':case '/':t+=e;break;case 'b':t+='\b';break;case 'f':t+='\f';break;case 'n':t+='\n';break;case 'r':t+='\r';break;case 't':t+='\t';break;
            case 'u':{unsigned u=hex4();if(u>=0xd800&&u<=0xdbff){if(p+2>s.size()||s[p++]!='\\'||s[p++]!='u')bad();unsigned low=hex4();if(low<0xdc00||low>0xdfff)bad();u=0x10000+((u-0xd800)<<10)+(low-0xdc00);}else if(u>=0xdc00&&u<=0xdfff)bad();utf8(t,u);break;}default:bad();}
        }bad();
    }
public:
    explicit Parser(const std::string & text):s(text){}
    Json value(unsigned depth=0){
        ws();if(depth>64||p==s.size())bad();
        if(s[p]=='"')return str();
        if(take('{')){Json::Object o;if(take('}'))return o;do{auto k=str();if(!take(':'))bad();if(!o.emplace(k,value(depth+1)).second)bad();}while(take(','));if(!take('}'))bad();return o;}
        if(take('[')){Json::Array a;if(take(']'))return a;do{a.push_back(value(depth+1));}while(take(','));if(!take(']'))bad();return a;}
        for(const auto & lit:{std::string("true"),std::string("false"),std::string("null")})if(s.compare(p,lit.size(),lit)==0){p+=lit.size();return lit=="null"?Json{}:Json(lit=="true");}
        const size_t start=p;if(s[p]=='-')++p;
        if(p==s.size())bad();
        if(s[p]=='0')++p;else {if(s[p]<'1'||s[p]>'9')bad();while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;}
        if(p<s.size()&&s[p]=='.'){++p;size_t b=p;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;if(b==p)bad();}
        if(p<s.size()&&(s[p]=='e'||s[p]=='E')){++p;if(p<s.size()&&(s[p]=='+'||s[p]=='-'))++p;size_t b=p;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;if(b==p)bad();}
        double n=std::stod(s.substr(start,p-start));if(!std::isfinite(n))bad();return n;
    }
    Json finish(){auto j=value();ws();if(p!=s.size())bad();return j;}
};
}
Json Json::Parse(const std::string & s){return Parser(s).finish();}
Json Json::ReadFile(const std::string & path){std::ifstream f(std::filesystem::u8path(path));if(!f)throw std::runtime_error("cannot read "+path);std::ostringstream s;s<<f.rdbuf();return Parse(s.str());}
} // namespace heteroloop
