CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -Wall -Wextra -Iinclude -pthread
LDFLAGS := -lX11 -ldl -lm -pthread

TARGET := bin/blackwell-cosmos

.PHONY: all run benchmark million clean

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

clean:
	rm -rf bin

