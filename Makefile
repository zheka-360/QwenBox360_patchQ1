# Builds QwenBox360 against xsdk (https://github.com/xenosworks/xsdk). Point XSDK_DIR at a checkout of that repo
# with its cross-compiler already built (xsdk's own Makefile, tools/toolchain/build.sh) and libxsdk.a already built
# (xsdk's `make build/libxsdk.a`, or just `make` for the whole SDK).
XSDK_DIR ?= ../xsdk
TOOLCHAIN ?= $(XSDK_DIR)/../xsdk-gcc/bin/powerpc-xsdk-elf-
PYTHON ?= python3

CC := $(TOOLCHAIN)gcc
HOST_CC ?= gcc
BUILD := build

CFLAGS := -mcpu=cell -fno-pic -std=gnu17 -O2 -g -Wall -Wextra -Isrc -I$(XSDK_DIR)/include -DXLM_CONSOLE
HOST_CFLAGS := -std=gnu17 -O3 -march=native -ffast-math -g -Wall -Wextra -Isrc
LDFLAGS := -static -nostdlib -T $(XSDK_DIR)/src/xsdk.ld
LIBS := -Wl,--start-group $(XSDK_DIR)/build/libxsdk.a -lstdc++ -lc -lm -lgcc -Wl,--end-group

COMMON_SRCS := gguf.c threadpool.c sample.c ops.c http.c applog.c console_display.c
GEMMA_SRCS := model.c infer.c tokenizer.c
QWEN_SRCS := model_qwen3.c infer_qwen3.c tokenizer_bpe.c

COMMON_OBJS := $(COMMON_SRCS:%.c=$(BUILD)/%.o)
GEMMA_OBJS := $(GEMMA_SRCS:%.c=$(BUILD)/%.o)
QWEN_OBJS := $(QWEN_SRCS:%.c=$(BUILD)/%.o)

.PHONY: all console native clean
all: console

# Console (Xbox 360) titles: a server (web UI on :8080, HDMI text display) and a CLI test driver, for each model.
console: $(BUILD)/xlm_server.xex $(BUILD)/qwen_server.xex $(BUILD)/xlm_test.xex $(BUILD)/qwen_test.xex

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/xlm_server.elf: $(BUILD)/server_main.o $(COMMON_OBJS) $(GEMMA_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILD)/qwen_server.elf: $(BUILD)/server_main_qwen3.o $(COMMON_OBJS) $(QWEN_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILD)/xlm_test.elf: $(BUILD)/main_test.o $(COMMON_OBJS) $(GEMMA_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILD)/qwen_test.elf: $(BUILD)/main_test_qwen3.o $(COMMON_OBJS) $(QWEN_OBJS)
	$(CC) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILD)/%.xex: $(BUILD)/%.elf
	$(PYTHON) $(XSDK_DIR)/tools/elf2xex.py $< $@

# Native (host) builds: xlm_test / qwen_test run gguf+inference on your own machine, no console needed, for testing
# the model logic in isolation from xsdk/VMX128 specifics (ops.c's SIMD paths self-test and fall back to scalar).
native: $(BUILD)/native/xlm_test $(BUILD)/native/qwen_test

$(BUILD)/native:
	mkdir -p $(BUILD)/native

$(BUILD)/native/%.o: src/%.c | $(BUILD)/native
	$(HOST_CC) $(HOST_CFLAGS) -c $< -o $@

NATIVE_COMMON := $(COMMON_SRCS:%.c=$(BUILD)/native/%.o)
NATIVE_GEMMA := $(GEMMA_SRCS:%.c=$(BUILD)/native/%.o)
NATIVE_QWEN := $(QWEN_SRCS:%.c=$(BUILD)/native/%.o)

$(BUILD)/native/xlm_test: $(BUILD)/native/main_test.o $(NATIVE_COMMON) $(NATIVE_GEMMA)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ $^ -lpthread -lm

$(BUILD)/native/qwen_test: $(BUILD)/native/main_test_qwen3.o $(NATIVE_COMMON) $(NATIVE_QWEN)
	$(HOST_CC) $(HOST_CFLAGS) -o $@ $^ -lpthread -lm

clean:
	rm -rf $(BUILD)
