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

test: build/demo build/test_interp build/test_window build/test_admit
	./build/demo > build/demo.txt
	diff -u examples/demo.expected build/demo.txt
	./build/test_interp
	./build/test_window
	./build/test_admit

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
