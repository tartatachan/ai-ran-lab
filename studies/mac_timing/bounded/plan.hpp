// AI-RAN Lab. Used inside namespace macpace, after the fixed Slot layout.
struct Plan {
    I guard = min_lead;
    int settle = 0;
    bool permit(I slack) {
        if (slack <= 200000) {
            settle = 16;
            return false;
        }
        if (settle) {
            --settle;
            return false;
        }
        return slack >= guard + 90000;
    }
    I deadline(I next, I ready) const {
        return std::min(next - guard, ready + 110000);
    }
    void observed(I delay) {
        if (delay > 180000) settle = 16;
        const I goal = std::clamp<I>(std::min(delay, max_lead) + 380000, min_lead, max_lead);
        guard = goal >= guard ? goal : (31*guard + goal)/32;
    }
};
