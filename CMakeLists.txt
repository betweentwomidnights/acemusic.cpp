cmake_minimum_required(VERSION 3.20)
project(acemusic_cpp VERSION 0.1.0 LANGUAGES C CXX)
include(CTest)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(backend CUDA VULKAN METAL HIP)
    option(ACEMUSIC_${backend} "Enable ${backend}" OFF)
    set(GGML_${backend} ${ACEMUSIC_${backend}} CACHE BOOL "" FORCE)
endforeach()
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(APPLE)
    set(ACEMUSIC_LOADER_PATH "@loader_path")
elseif(UNIX)
    set(ACEMUSIC_LOADER_PATH "$ORIGIN")
endif()
if(UNIX)
    set(CMAKE_INSTALL_RPATH "${ACEMUSIC_LOADER_PATH}")
endif()
add_subdirectory(ggml)
add_library(acemusic-render STATIC src/render_flow.cpp src/render_decode.cpp src/sample.cpp)
set_target_properties(acemusic-render PROPERTIES POSITION_INDEPENDENT_CODE ON
                       CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(acemusic-render PUBLIC ggml)

add_library(acemusic SHARED src/libacemusic.cpp)
target_compile_definitions(acemusic PRIVATE ACEMUSIC_BUILD_DLL)
target_include_directories(acemusic PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                          $<INSTALL_INTERFACE:include>)
target_link_libraries(acemusic PRIVATE acemusic-render)
set_target_properties(acemusic PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 1
                       CXX_VISIBILITY_PRESET hidden)

add_executable(acemusic-decode src/decode.cpp)
target_link_libraries(acemusic-decode PRIVATE acemusic-render)
add_executable(acemusic-score src/score.cpp src/score_transform.cpp src/abc_score.cpp)
add_executable(acemusic-splice src/splice.cpp)
if(BUILD_TESTING)
    add_executable(acemusic-abi-test tests/abi.c)
    target_link_libraries(acemusic-abi-test PRIVATE acemusic)
    add_test(NAME abi COMMAND acemusic-abi-test)
    add_executable(acemusic-sampling-test tests/sampling.cpp)
    target_include_directories(acemusic-sampling-test PRIVATE src)
    add_test(NAME sampling COMMAND acemusic-sampling-test)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME cover COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cover.py")
        add_test(NAME conditions COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_conditions.py")
        add_test(NAME native-controls COMMAND Python3::Interpreter
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_native_controls.py"
                 $<TARGET_FILE:acemusic-score> $<TARGET_FILE:acemusic-splice>)
    endif()
    add_executable(acemusic-probe tests/probe.cpp)
    target_include_directories(acemusic-probe PRIVATE src)
    target_link_libraries(acemusic-probe PRIVATE ggml)
    option(ACEMUSIC_MODEL_TESTS "Run parity tests with local checkpoints and upstream reference" OFF)
    if(ACEMUSIC_MODEL_TESTS)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME projections COMMAND Python3::Interpreter tests/projections.py $<TARGET_FILE:acemusic-probe>)
        add_test(NAME decoder COMMAND Python3::Interpreter tests/decoder_parity.py $<TARGET_FILE:acemusic-decode>)
        add_test(NAME transformers COMMAND Python3::Interpreter tests/transformer_parity.py
                 $<TARGET_FILE:acemusic-lm> $<TARGET_FILE:acemusic-condition>)
        add_test(NAME flow COMMAND Python3::Interpreter tests/flow_parity.py $<TARGET_FILE:acemusic-flow>)
        set_tests_properties(projections decoder transformers flow PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" RUN_SERIAL TRUE)
    endif()
endif()
add_executable(acemusic-lm src/lm.cpp)
target_link_libraries(acemusic-lm PRIVATE acemusic-render)
add_executable(acemusic-condition src/condition.cpp)
target_link_libraries(acemusic-condition PRIVATE ggml)


add_executable(acemusic-flow src/flow.cpp)
target_link_libraries(acemusic-flow PRIVATE acemusic-render)

include(GNUInstallDirs)
set(ACEMUSIC_TOOLS acemusic-lm acemusic-condition acemusic-flow acemusic-decode acemusic-score acemusic-splice)
set_target_properties(${ACEMUSIC_TOOLS} PROPERTIES
    INSTALL_RPATH "${ACEMUSIC_LOADER_PATH}/../${CMAKE_INSTALL_LIBDIR}")
install(TARGETS acemusic EXPORT acemusic-targets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS ${ACEMUSIC_TOOLS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(EXPORT acemusic-targets NAMESPACE acemusic:: FILE acemusic-config.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/acemusic)
include(CMakePackageConfigHelpers)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/acemusic-config-version.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/acemusic-config-version.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/acemusic)
install(DIRECTORY include/acemusic DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
