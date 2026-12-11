#pragma once
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace heteroloop {
class Json {
public:
    using Object=std::map<std::string,Json>;
    using Array=std::vector<Json>;
    Json() : value_(nullptr) {}
    Json(std::nullptr_t) : value_(nullptr) {}
    Json(bool b) : value_(b) {}
    Json(double n) : value_(n) {}
    Json(int n) : value_(double(n)) {}
    Json(const char * s) : value_(std::string(s)) {}
    Json(std::string s) : value_(std::move(s)) {}
    Json(Object o) : value_(std::move(o)) {}
    Json(Array a) : value_(std::move(a)) {}
    const Json & at(const std::string & k) const;
    const Object & object() const;
    const Array & array() const;
    double number() const;
    bool boolean() const;
    const std::string & string() const;
    bool is_null() const {return std::holds_alternative<std::nullptr_t>(value_);}
    std::string Dump() const;
    static Json Parse(const std::string &);
    static Json ReadFile(const std::string &);
private:
    std::variant<std::nullptr_t,bool,double,std::string,Object,Array> value_;
};
} // namespace heteroloop
