# Build outside the frozen package using the exact historical compiler flags.
.PHONY: online example-budget
online: example-budget
	$(CXX) $(REPL_FLAGS) -I"$(STUDY_DIR)" -Isrc/runtime $(SHARE) "$(OUT)/replicate.cpp" $(filter-out src/runtime/replicate.cpp,$(REPL_SRC)) $(REPL_LIBS) -o "$(OUT)/online.so.tmp"
	mv "$(OUT)/online.so.tmp" "$(OUT)/online.so"

example-budget:
	mkdir -p "$(OUT)"
	$(CXX) $(CXXFLAGS) -I"$(STUDY_DIR)" "$(STUDY_DIR)/test_online.cpp" -o "$(OUT)/test_online"
	"$(OUT)/test_online"
