# Bounded wait control

This separate timing check compares the main thread with and without a short sleep. The requested sleep is at most 110 µs. Lead time is 480–650 µs. Under 200 µs of slack or after an overshoot exceeding 180 µs, suppress sleep for 16 clear completions. Use only the original six memory-replay conditions. Report CPU cost, repeated latency differences and missed deadlines. This check cannot change the selected profile or the held-out comparison.
