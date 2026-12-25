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

test: tests/*.cpp include/*.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) tests/test_physics.cpp -o bin/test-physics
	$(CXX) $(CXXFLAGS) tests/test_audio_shutdown.cpp -o bin/test-audio
	$(CXX) $(CXXFLAGS) tests/test_recorder.cpp -o bin/test-recorder
	./bin/test-physics
	./bin/test-audio
	./bin/test-recorder

clean:
	rm -rf bin

