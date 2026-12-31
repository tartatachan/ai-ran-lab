# Use the same target flags and unmodified PHY as make reproduce.
SR := studies/reserve
RB := build/reserve
.PHONY: reserve reserve-example
reserve-example: | build
	mkdir -p $(RB)
	$(CXX) $(CXXFLAGS) -Iinclude/airan $(SR)/test_reserve.cpp -o $(RB)/test_reserve
	$(RB)/test_reserve

reserve: reserve-example
	$(CXX) $(REPL_FLAGS) -I$(SR) -I$(RB) -Isrc/runtime $(SHARE) $(SR)/native.cpp $(filter-out src/runtime/replicate.cpp,$(REPL_SRC)) $(REPL_LIBS) -o $(RB)/reserve.so.tmp
	mv $(RB)/reserve.so.tmp $(RB)/reserve.so
