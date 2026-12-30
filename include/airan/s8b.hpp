// Host memory block and metadata used by the streaming adapter.
#pragma once
#include <algorithm>
#include <chrono>
#include <complex>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>

namespace s8b {
using IQ=std::complex<float>;
using I=std::int64_t;
static_assert(sizeof(IQ)==8 && std::numeric_limits<float>::is_iec559);
constexpr size_t capacity=16384;
inline void require(bool ok,const char *s) {
    if (!ok) throw std::runtime_error(s);
}
struct Meta {
    I seq=0, request=0, count=0, host_ns=0, tick=0, fragment=0, code=0;
    bool timed=false, more=false, oos=false, sob=false, eob=false;
};
struct Block { Meta m; IQ iq[capacity]; };
}
