# Included after the 04d7f79 release Makefile to reuse the exact receiver flags.
.PHONY: pace
pace:
	$(CXX) $(REPL_FLAGS) -I"$(TIMING)" -Isrc/runtime $(SHARE) "$(WORK)/replicate.cpp" $(filter-out src/runtime/replicate.cpp,$(REPL_SRC)) $(REPL_LIBS) -o "$(WORK)/paced.so.tmp"
	mv "$(WORK)/paced.so.tmp" "$(WORK)/paced.so"
	$(CXX) $(CXXFLAGS) -I"$(TIMING)" "$(TIMING)/test_pacer.cpp" -o "$(WORK)/test_pacer"
	"$(WORK)/test_pacer"
