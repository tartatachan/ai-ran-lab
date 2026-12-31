#include "pacer.hpp"
#include <cassert>
#include <array>
#include <thread>
int main() {
    macpace::Plan p;
    assert(!p.permit(0) && p.settle == 2);
    assert(!p.permit(-5000000) && !p.permit(120000));
    assert(!p.permit(400000) && !p.permit(400000));
    assert(p.permit(400000));
    p.observed(9000000);
    assert(p.guard == macpace::max_lead && !p.permit(360000));
    for (int i=0;i<512;++i) p.observed(0);
    assert(p.guard == macpace::min_lead);
    std::array<macpace::Slot,324> slots{};
    assert(mac_bind(nullptr, 324) && mac_bind(slots.data(), 323));
    assert(!mac_bind(slots.data(),324) && mac_bind(slots.data(),324));
    std::thread t([]{
        std::array<macpace::Slot,324> own{};
        assert(!mac_bind(own.data(),324));
        macpace::local.used = 324;
        assert(!mac_release());
    });
    t.join();
    assert(mac_release() && mac_release());
    assert(!mac_bind(slots.data(),324));
    macpace::local.used = 324;
    assert(!mac_release());
}
