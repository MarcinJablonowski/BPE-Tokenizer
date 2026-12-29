cmake_minimum_required(VERSION 3.20)
project(TokenizerBPE LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(bpe_tokenizer STATIC
    src/BPETokenizer.cpp
    src/BPETokenizer.h
    src/Trie.cpp
    src/Trie.h
)

target_include_directories(bpe_tokenizer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:include>
)

option(BPE_BUILD_PYTHON "Build Python bindings via nanobind" OFF)

if(BPE_BUILD_PYTHON)
    find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)
    if(NOT nanobind_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_DIR
            RESULT_VARIABLE nanobind_FOUND
        )
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_core
        NB_STATIC
        bindings/bpe_tokenizer_py.cpp
    )

    target_include_directories(_core PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )

    target_link_libraries(_core PRIVATE
        bpe_tokenizer
    )

    add_custom_command(TARGET _core POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:_core>
            "${CMAKE_CURRENT_SOURCE_DIR}/python/bpe_tokenizer/$<TARGET_FILE_NAME:_core>"
    )

    install(TARGETS _core
        LIBRARY DESTINATION bpe_tokenizer
        RUNTIME DESTINATION bpe_tokenizer
    )
endif()

if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME AND NOT BPE_BUILD_PYTHON)
    enable_testing()

    add_executable(test_tokenizer
        tests/test_tokenizer.cpp
    )

    target_link_libraries(test_tokenizer PRIVATE bpe_tokenizer)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(tokenizer_cli main.cpp)
    target_link_libraries(tokenizer_cli PRIVATE bpe_tokenizer)
endif()

install(TARGETS bpe_tokenizer
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES src/BPETokenizer.h src/Trie.h DESTINATION include)
