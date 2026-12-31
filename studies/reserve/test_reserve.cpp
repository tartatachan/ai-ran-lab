#include "reserve.hpp"
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

int main() {
    using namespace reserve;
    std::vector<float> models(params * members), prices(entries, .7f);
    Input data{models.data(), prices.data(), true};
    float w[1024]{}, x[26]{};
    w[0] = net; w[1] = .3f; w[1022] = 1.f;
    std::fill_n(w + 28, 26, 1.f);
    assert(!valid(w));
    {
        Binding guard(data);
        assert(valid(w) && score(x, w, 1) == .5f);
        w[28] = 0.f;
        assert(!valid(w));
        w[28] = 1.f;
        w[1023] = std::numeric_limits<float>::quiet_NaN();
        assert(!valid(w));
        w[1023] = 0.f;
        std::thread other([&] {
            assert(!active);
            Input fixed{models.data(), prices.data(), false};
            Binding local(fixed);
            Controller c;
            assert(c.offer(0, .5f, .3f));
        });
        other.join();
        assert(active == &data);
        Controller c;
        assert(!c.offer(0, .5f, .3f));
        assert(c.offer(1, .7f, .9f));  // equality, followed by a deadline veto
        assert(c.offer(2, .9f, .3f));
        c.commit();
        assert(!c.offer(3, 1.f, .3f));  // credit
        try { c.offer(3, .7f, .5f); assert(false); } catch (int rc) { assert(rc == -95); }
        try { Binding nested(data); assert(false); } catch (int rc) { assert(rc == -94); }
        Controller dense;
        for (int t = 0; t < slots; ++t) if (dense.offer(t, 1.f, 0.f)) dense.commit();
        assert(dense.ledger.n == 7);
        Controller sparse;
        for (int t = 0; t < slots; t += 25) if (sparse.offer(t, 1.f, 0.f)) sparse.commit();
        assert(sparse.ledger.n == 12 && !sparse.offer(323, 1.f, 0.f));
        sparse = {};
        assert(sparse.offer(0, 1.f, 0.f));
    }
    assert(!active);
    std::cout << "PASS score 0.5, reserve, veto, reset, 7/12 retries, thread isolation\n";
}
