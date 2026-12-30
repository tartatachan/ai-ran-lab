CC ?= cc
CXX ?= c++
WARN := -Wall -Wextra -Wpedantic
COMMON := -Iinclude -O2 -fno-fast-math -ffp-contract=off
CFLAGS := $(COMMON) $(WARN) -std=c11
CXXFLAGS := $(COMMON) $(WARN) -std=c++17 -pthread -UNDEBUG
HEADERS := $(wildcard include/airan/*.h include/airan/*.hpp)

.PHONY: demo test
demo: build/demo
	./build/demo

test: build/demo build/test_interp build/test_window build/test_admit receiver policies \
      build/test_states build/test_framer build/test_resampler
	./build/demo > build/demo.txt
	diff -u examples/demo.expected build/demo.txt
	./build/test_interp
	./build/test_window
	./build/test_admit
	./build/test_states
	./build/test_framer
	./build/test_resampler

build:
	mkdir -p build

build/interp.o: src/phy/interp.c include/airan/interp.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/demo: examples/demo.cpp build/interp.o $(HEADERS)
	$(CXX) $(CXXFLAGS) $< build/interp.o -o $@

build/test_interp: tests/test_interp.cpp build/interp.o $(HEADERS)
	$(CXX) $(CXXFLAGS) $< build/interp.o -o $@

build/test_%: tests/test_%.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) $< -o $@

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
SIMENV := OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
          MPLCONFIGDIR="$(CURDIR)/build/matplotlib" XDG_CACHE_HOME="$(CURDIR)/build/cache"
CPPFLAGS := -Iinclude/airan -Isrc/phy -Iexperiments/loop5 -Iexperiments/loop3 -Iexperiments/layer3c -Iexperiments/layer3d -DS6B_MODE=3 -DAIRAN_PORTABLE
SHARE := $(if $(filter Darwin,$(shell uname -s)),-dynamiclib,-shared)
PHY := src/runtime/bridge.cpp src/runtime/clock.cpp src/phy/s8c_grid.cpp src/phy/flood.cpp src/phy/memory.cpp
POLICY := experiments/loop3/decoder.cpp experiments/loop4/restore.cpp experiments/loop5/gain.cpp
MODULES := layer3a layer3b layer3c layer3d layer3e async1 async2 async3 async4
PROGRAMS := $(addprefix build/,$(MODULES))
DEPS := $(wildcard include/airan/* experiments/*/*.hpp src/phy/* src/runtime/* experiments/loop*/*.cpp)
.PHONY: receiver policies
receiver: build/receiver.so
build/receiver.so: $(PHY) $(POLICY) $(DEPS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(SHARE) $(PHY) $(POLICY) -o $@

build/%: experiments/%/example.cpp $(DEPS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@
policies: $(PROGRAMS)
	@set -e; for bin in $(PROGRAMS); do ./$$bin; done

build/test_states: tests/s6b/states.cpp src/phy/flood.cpp $(DEPS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< src/phy/flood.cpp -o $@
build/test_framer: tests/s8a/framer.cpp $(DEPS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@
build/test_resampler: tests/s8b3/window.cpp $(DEPS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@

.PHONY: replay test-replay cross-layer
replay: receiver
	$(SIMENV) "$(PYTHON)" -B python/experiment.py
test-replay: receiver
	$(SIMENV) "$(PYTHON)" -B -m unittest discover -s python -v

cross-layer: receiver
	$(SIMENV) "$(PYTHON)" -B python/cross_layer.py

# Use the original Apple FFT for the historical protocol. Keep the small example portable.
REPL_FLAGS := $(filter-out -DAIRAN_PORTABLE,$(CPPFLAGS)) $(CXXFLAGS) -O3 -fPIC -DAIRAN_REPLICATION
REPL_LIBS := $(if $(filter Darwin,$(shell uname -s)),-framework Accelerate,-lcrypto)
REPL_SRC := src/runtime/replicate.cpp src/phy/track.cpp $(filter-out src/runtime/bridge.cpp,$(PHY)) $(POLICY)
build/replication.so: $(REPL_SRC) $(DEPS) Makefile | build
	$(CXX) $(REPL_FLAGS) $(SHARE) $(REPL_SRC) $(REPL_LIBS) -o $@.tmp
	mv $@.tmp $@

# The campaign uses a separate binary and isolated, write-once run directories.
JOBS ?= 2
STUDY := $(SIMENV) PYTHONPATH="$(CURDIR)/python" "$(PYTHON)" -B -P -m replication
REPRO_ROOT ?= build/reproduction
SMOKE_ROOT ?= build/reproduction-smoke
.PHONY: reproduce reproduce-smoke reproduce-fixed score-reproduction test-replication
reproduce: build/replication.so
	$(STUDY) --root "$(abspath $(REPRO_ROOT))" --jobs $(JOBS)
reproduce-smoke: build/replication.so
	$(STUDY) --root "$(abspath $(SMOKE_ROOT))" --jobs $(JOBS) --smoke
reproduce-fixed: build/replication.so
	$(STUDY) --root "$(abspath $(REPRO_ROOT))" --jobs $(JOBS) --fixed-only
score-reproduction:
	$(STUDY) --root "$(abspath $(REPRO_ROOT))" --score-only
test-replication: build/replication.so
	$(STUDY) --test
