# Compiler
CXX = g++

# Compiler flags
CXXFLAGS = -std=c++20 -Wall -Wextra

# Debug 
DEBUGFLAGS = -g -o
# Target executables
TARGET = read
DEBUG = debug 
# Source file
SRC = src/read.cpp src/decisiontree.cpp

# Default target
all: $(TARGET)

# Build target
$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

# Debug target
debug: $(TARGET)
	$(CXX) $(CXXFLAGS) -g -o $(DEBUG) $(SRC) 
# Run the program (assumes TestReviews.csv is in ./data/)
run: $(TARGET)
	@echo "Running program"
	./$(TARGET)


# Clean up build files
clean:
	rm -f $(TARGET) *.exe