CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Iinclude -pthread
LDFLAGS := -lX11 -ldl -lm -pthread

TARGET := bin/blackwell-cosmos

.PHONY: all run benchmark million test clean

all: $(TARGET)

$(TARGET): src/main.cpp include/*.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/main.cpp -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

million: $(TARGET)
	./$(TARGET) --particles 1048576

benchmark: $(TARGET)
	./$(TARGET) --benchmark

test: tests/test_physics.cpp include/harmonices_import.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) tests/test_physics.cpp -o bin/test-physics
	./bin/test-physics

clean:
	rm -rf bin

