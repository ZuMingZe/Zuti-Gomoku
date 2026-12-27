cmake_minimum_required(VERSION 3.21)

project(GomokuCPU VERSION 1.0.0 LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "GomokuCPU builds a native Windows application.")
endif()

if(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set(GMK_ARCH_NAME "x86")
else()
    set(GMK_ARCH_NAME "x64")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Static C++ runtime: the executable must run without the VC++ redistributable.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Keep all executables in one predictable directory, for both single-config
# and Visual Studio (multi-config) generators.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(config IN ITEMS Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" config_upper)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config_upper} "${CMAKE_BINARY_DIR}/bin")
endforeach()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/weights/Zuti-Gomoku1-easy-0.16m.gmk")
    message(WARNING
        "weights/Zuti-Gomoku1-easy-0.16m.gmk not found. Run export_model.py before building. "
        "The GomokuAI post-build copy step will fail until the file exists.")
endif()

add_library(gmk_core STATIC
    src/gmk_model.cpp
    src/gomoku.cpp
)
target_include_directories(gmk_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(gmk_core PUBLIC
    UNICODE
    _UNICODE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    WINVER=0x0A00
    _WIN32_WINNT=0x0A00
    NTDDI_VERSION=0x0A000000
)
if(MSVC)
    target_compile_options(gmk_core PRIVATE /W4 /permissive- /utf-8)
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        target_compile_options(gmk_core PRIVATE /arch:SSE2)
    endif()
else()
    target_compile_options(gmk_core PRIVATE -Wall -Wextra -Wpedantic)
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        target_compile_options(gmk_core PRIVATE -msse2)
    endif()
endif()

if(MINGW)
    add_link_options(-static -static-libgcc -static-libstdc++)
endif()

# Resource files are compiled from the build directory, so copy them there to
# keep the resource script independent of non-ASCII source paths.
configure_file(src/app.rc       "${CMAKE_CURRENT_BINARY_DIR}/app.rc"       COPYONLY)
configure_file(src/app.manifest "${CMAKE_CURRENT_BINARY_DIR}/app.manifest" COPYONLY)
configure_file(src/app.ico      "${CMAKE_CURRENT_BINARY_DIR}/app.ico"      COPYONLY)
configure_file(src/resource.h   "${CMAKE_CURRENT_BINARY_DIR}/resource.h"   COPYONLY)

add_executable(GomokuAI WIN32
    src/main_win32.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/app.rc"
)
target_include_directories(GomokuAI PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(GomokuAI PRIVATE gmk_core user32 gdi32 shell32)
if(MSVC)
    target_compile_options(GomokuAI PRIVATE /W4 /permissive- /utf-8)
    # The manifest is embedded by app.rc; do not let link.exe add another one.
    target_link_options(GomokuAI PRIVATE "/MANIFEST:NO")
else()
    target_compile_options(GomokuAI PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_custom_command(TARGET GomokuAI POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/weights/Zuti-Gomoku1-easy-0.16m.gmk"
            "$<TARGET_FILE_DIR:GomokuAI>/Zuti-Gomoku1-easy-0.16m.gmk"
    COMMENT "Copying Zuti-Gomoku1-easy-0.16m.gmk next to ${GMK_ARCH_NAME} GomokuAI.exe"
    VERBATIM
)

add_executable(gmk_infer src/gmk_infer.cpp)
target_link_libraries(gmk_infer PRIVATE gmk_core)
if(MSVC)
    target_compile_options(gmk_infer PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(gmk_infer PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(gmk_selftest tests/selftest.cpp)
target_link_libraries(gmk_selftest PRIVATE gmk_core)
target_include_directories(gmk_selftest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(MSVC)
    target_compile_options(gmk_selftest PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(gmk_selftest PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(MINGW)
    target_link_options(gmk_infer PRIVATE -municode)
    target_link_options(gmk_selftest PRIVATE -municode)
endif()

include(CTest)
if(BUILD_TESTING AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/weights/Zuti-Gomoku1-easy-0.16m.gmk" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference_vectors.bin")
    add_test(NAME model_reference_vectors
        COMMAND gmk_selftest
                "${CMAKE_CURRENT_SOURCE_DIR}/weights/Zuti-Gomoku1-easy-0.16m.gmk"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/reference_vectors.bin"
    )
endif()

install(TARGETS GomokuAI gmk_infer RUNTIME DESTINATION .)
install(FILES weights/Zuti-Gomoku1-easy-0.16m.gmk DESTINATION .)
