cmake_minimum_required(VERSION 3.13)

set(PICO_BOARD seeed_xiao_rp2040 CACHE STRING "Board type")

# Pull in Pico SDK (supports -DPICO_SDK_PATH=... or PICO_SDK_PATH env var)
if(NOT DEFINED PICO_SDK_PATH)
    set(PICO_SDK_PATH "$ENV{PICO_SDK_PATH}")
endif()
if(NOT PICO_SDK_PATH)
    set(PICO_SDK_PATH "$ENV{HOME}/pico-sdk")
endif()
include("${PICO_SDK_PATH}/external/pico_sdk_import.cmake")

project(furuta_firmware C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(firmware
    firmware.c
)

target_link_libraries(firmware
    pico_stdlib
    hardware_gpio
    hardware_i2c
    hardware_uart
    hardware_timer
    hardware_irq
)

# Use USB CDC for host protocol; keep UART0 completely free for TMC2209
pico_enable_stdio_usb(firmware 1)
pico_enable_stdio_uart(firmware 0)

# Disable CRLF translation on USB stdout so binary packets are never corrupted!
target_compile_definitions(firmware PRIVATE
    PICO_STDIO_ENABLE_CRLF_SUPPORT=0
    PICO_STDIO_DEFAULT_CRLF=0
)

pico_add_extra_outputs(firmware)
