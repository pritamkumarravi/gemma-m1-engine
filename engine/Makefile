CXXFLAGS = -std=c++20 -O2 -Wall -Wextra
LINK = clang++ $^ -framework Metal -framework Foundation -ledit -o $@
HEADERS = chat.h gemma.h gguf.h gpu.h sampler.h tokenizer.h weights.h

all: gemma bench

gemma: build/main.o build/chat.o build/gemma.o build/tokenizer.o build/gguf.o build/gpu.o
	$(LINK)

bench: build/bench.o build/gguf.o build/gpu.o
	$(LINK)

build/%.o: %.cpp $(HEADERS) | build
	clang++ $(CXXFLAGS) -c $< -o $@

build/gpu.o: gpu.mm gpu.h | build
	clang++ $(CXXFLAGS) -fobjc-arc -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build gemma bench

.PHONY: all clean
