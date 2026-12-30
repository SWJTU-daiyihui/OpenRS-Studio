cmake_minimum_required(VERSION 3.24)
project(OpenRSStudio VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

# Skip Qt internal deployment hooks during CMake generation; packaging is handled
# explicitly by scripts/package_release.ps1.
set(QT_SKIP_SETUP_DEPLOYMENT TRUE)

option(OPENRS_ENABLE_OPENMP "Enable OpenMP multi-core parallel acceleration" ON)
option(OPENRS_ENABLE_ONNXRUNTIME "Enable ONNX Runtime C++ AI inference engine" ON)

# ---------------------------------------------------------------------------
# Portable Qt6 Discovery
# Automatically use a sibling local Qt SDK when CMAKE_PREFIX_PATH is unset,
# while allowing CI / vcpkg / conda builds to supply standard CMAKE_PREFIX_PATH.
# ---------------------------------------------------------------------------
get_filename_component(_openrs_local_qt
    "${CMAKE_CURRENT_SOURCE_DIR}/../06_环境配置/Qt/6.8.3/msvc2022_64" ABSOLUTE)
if(NOT CMAKE_PREFIX_PATH AND EXISTS "${_openrs_local_qt}/lib/cmake/Qt6/Qt6Config.cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${_openrs_local_qt}")
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets)

# ---------------------------------------------------------------------------
# Portable GDAL / OGR Discovery
# 1. If GDAL_ROOT (default C:/OSGeo4W) contains gdal_priv.h and gdal_i/gdal
#    import library, resolve directly with cache-free lookup (avoids broken
#    relocatable paths in OSGeo4W's bundled GDAL-targets.cmake).
# 2. Otherwise use standard find_package(GDAL) for conda-forge, vcpkg, or Linux.
#    Exposes gdal_priv.h, gdal_alg.h, and ogrsf_frmts.h across all layers.
# ---------------------------------------------------------------------------
set(GDAL_ROOT "C:/OSGeo4W" CACHE PATH "GDAL / OSGeo4W installation prefix")

if(EXISTS "${GDAL_ROOT}/include/gdal_priv.h" AND
   (EXISTS "${GDAL_ROOT}/lib/gdal_i.lib" OR EXISTS "${GDAL_ROOT}/lib/gdal.lib"))
    unset(GDAL_INCLUDE_DIR CACHE)
    unset(GDAL_LIBRARY CACHE)
    find_path(GDAL_INCLUDE_DIR gdal_priv.h
        PATHS "${GDAL_ROOT}/include"
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_library(GDAL_LIBRARY NAMES gdal_i gdal
        PATHS "${GDAL_ROOT}/lib"
        NO_DEFAULT_PATH NO_CACHE REQUIRED)
    add_library(OpenRS::GDAL INTERFACE IMPORTED)
    target_include_directories(OpenRS::GDAL INTERFACE "${GDAL_INCLUDE_DIR}")
    target_link_libraries(OpenRS::GDAL INTERFACE "${GDAL_LIBRARY}")
else()
    find_package(GDAL QUIET)
    if(NOT GDAL_FOUND)
        find_package(GDAL CONFIG REQUIRED)
    endif()
    add_library(OpenRS::GDAL INTERFACE IMPORTED)
    if(TARGET GDAL::GDAL)
        target_link_libraries(OpenRS::GDAL INTERFACE GDAL::GDAL)
    else()
        target_include_directories(OpenRS::GDAL INTERFACE ${GDAL_INCLUDE_DIRS})
        target_link_libraries(OpenRS::GDAL INTERFACE ${GDAL_LIBRARIES})
    endif()
endif()

# ---------------------------------------------------------------------------
# Optional OpenMP Support
# ---------------------------------------------------------------------------
if(OPENRS_ENABLE_OPENMP)
    find_package(OpenMP)
endif()

# ---------------------------------------------------------------------------
# Optional Microsoft ONNX Runtime C++ SDK Discovery (v1.20+)
# Defaults to ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime provisioned
# by scripts/setup_onnxruntime.ps1, or user-supplied ONNXRUNTIME_ROOT.
# ---------------------------------------------------------------------------
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "ONNX Runtime C++ SDK installation prefix")
set(OPENRS_HAS_ONNXRUNTIME FALSE)
set(ONNXRUNTIME_BIN_DIR "")

if(OPENRS_ENABLE_ONNXRUNTIME)
    unset(ONNXRUNTIME_INCLUDE_DIR CACHE)
    unset(ONNXRUNTIME_LIBRARY CACHE)
    if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
        find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
            PATHS "${ONNXRUNTIME_ROOT}/include"
            NO_DEFAULT_PATH NO_CACHE)
        find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
            PATHS "${ONNXRUNTIME_ROOT}/lib" "${ONNXRUNTIME_ROOT}/bin"
            NO_DEFAULT_PATH NO_CACHE)
        if(EXISTS "${ONNXRUNTIME_ROOT}/bin")
            set(ONNXRUNTIME_BIN_DIR "${ONNXRUNTIME_ROOT}/bin")
        endif()
    else()
        find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h NO_CACHE)
        find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime NO_CACHE)
    endif()

    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
        set(OPENRS_HAS_ONNXRUNTIME TRUE)
        add_library(OpenRS::ONNXRuntime INTERFACE IMPORTED)
        target_include_directories(OpenRS::ONNXRuntime INTERFACE "${ONNXRUNTIME_INCLUDE_DIR}")
        target_link_libraries(OpenRS::ONNXRuntime INTERFACE "${ONNXRUNTIME_LIBRARY}")
        message(STATUS "Found ONNX Runtime C++ SDK: ${ONNXRUNTIME_LIBRARY}")
    else()
        message(WARNING "OPENRS_ENABLE_ONNXRUNTIME is ON, but ONNX Runtime SDK was not found at '${ONNXRUNTIME_ROOT}'. Run scripts/setup_onnxruntime.ps1 to enable AI inference.")
    endif()
endif()

function(openrs_configure_target target_name)
    target_compile_definitions(${target_name} PUBLIC
        $<$<PLATFORM_ID:Windows>:NOMINMAX WIN32_LEAN_AND_MEAN>
    )
    target_compile_options(${target_name} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/utf-8>
    )
endfunction()

# Windows 11 and GitHub Actions windows-latest include an older System32\onnxruntime.dll,
# which the OS loader searches ahead of PATH. Copy the SDK's ONNX Runtime DLLs
# side-by-side into each executable's output directory so v1.20+ always loads first.
function(openrs_deploy_onnxruntime_runtime target_name)
    if(WIN32 AND OPENRS_HAS_ONNXRUNTIME AND EXISTS "${ONNXRUNTIME_BIN_DIR}/onnxruntime.dll")
        file(GLOB _openrs_ort_dlls "${ONNXRUNTIME_BIN_DIR}/*.dll")
        foreach(_ort_dll IN LISTS _openrs_ort_dlls)
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_ort_dll}"
                    "$<TARGET_FILE_DIR:${target_name}>"
                VERBATIM
            )
        endforeach()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Layer 1: Core Raster I/O, Statistics, and Band Arithmetic Library
# ---------------------------------------------------------------------------
add_library(openrs_core STATIC
    src/core/RasterDocument.cpp
    src/core/RasterDocument.h
    src/core/RasterStatistics.cpp
    src/core/RasterStatistics.h
    src/core/RasterArithmetic.cpp
    src/core/RasterArithmetic.h
)
target_include_directories(openrs_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
)
target_link_libraries(openrs_core PUBLIC
    Qt6::Widgets
    OpenRS::GDAL
)
openrs_configure_target(openrs_core)

# ---------------------------------------------------------------------------
# Layer 2: Remote Sensing Algorithm, OGR Vectorization, ONNX AI & Pipeline Library
# ---------------------------------------------------------------------------
file(GLOB ALG_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/alg/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/alg/*.h"
)
if(ALG_SOURCES)
    add_library(openrs_alg STATIC ${ALG_SOURCES})
    target_include_directories(openrs_alg PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src/alg"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    )
    target_link_libraries(openrs_alg PUBLIC
        openrs_core
        Qt6::Widgets
        OpenRS::GDAL
    )
    if(OPENRS_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(openrs_alg PUBLIC OpenMP::OpenMP_CXX)
    endif()
    if(OPENRS_HAS_ONNXRUNTIME)
        target_compile_definitions(openrs_alg PUBLIC OPENRS_HAS_ONNXRUNTIME=1)
        target_link_libraries(openrs_alg PUBLIC OpenRS::ONNXRuntime)
    endif()
    openrs_configure_target(openrs_alg)
endif()

# ---------------------------------------------------------------------------
# Layer 3: OpenRS Studio Desktop Workstation Executable
# Console subsystem is intentionally preserved on Windows so headless --smoke,
# --pipeline, and --export-map CLI runs emit clean diagnostic stdout.
# ---------------------------------------------------------------------------
file(GLOB GUI_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gui/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gui/*.h"
)
if(GUI_SOURCES)
    add_executable(OpenRS-Studio ${GUI_SOURCES})
    target_include_directories(OpenRS-Studio PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/gui"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/alg"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    )
    target_link_libraries(OpenRS-Studio PRIVATE
        openrs_core
        Qt6::Widgets
        OpenRS::GDAL
    )
    if(TARGET openrs_alg)
        target_link_libraries(OpenRS-Studio PRIVATE openrs_alg)
    endif()
    if(OPENRS_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(OpenRS-Studio PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(OPENRS_HAS_ONNXRUNTIME)
        target_compile_definitions(OpenRS-Studio PRIVATE OPENRS_HAS_ONNXRUNTIME=1)
        target_link_libraries(OpenRS-Studio PRIVATE OpenRS::ONNXRuntime)
    endif()
    openrs_configure_target(OpenRS-Studio)
    openrs_deploy_onnxruntime_runtime(OpenRS-Studio)

    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT OpenRS-Studio)
    if(MSVC AND EXISTS "${_openrs_local_qt}/bin" AND EXISTS "${GDAL_ROOT}/bin")
        set(_openrs_vs_path "${_openrs_local_qt}/bin;${GDAL_ROOT}/bin")
        if(OPENRS_HAS_ONNXRUNTIME AND EXISTS "${ONNXRUNTIME_BIN_DIR}")
            set(_openrs_vs_path "${ONNXRUNTIME_BIN_DIR};${_openrs_vs_path}")
        endif()
        set_target_properties(OpenRS-Studio PROPERTIES
            VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            VS_DEBUGGER_ENVIRONMENT
                "PATH=${_openrs_vs_path};%PATH%\nPROJ_DATA=${GDAL_ROOT}/share/proj\nGDAL_DATA=${GDAL_ROOT}/apps/gdal/share/gdal\nGDAL_DRIVER_PATH=disable\nQT_PLUGIN_PATH=${_openrs_local_qt}/plugins\nQT_QPA_PLATFORM_PLUGIN_PATH=${_openrs_local_qt}/plugins/platforms\nQT_QPA_PLATFORM=windows"
        )
    endif()
endif()

# ---------------------------------------------------------------------------
# Regression Test Suite (CTest)
# ---------------------------------------------------------------------------
enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.h"
)
if(TEST_SOURCES)
    add_executable(openrs_tests ${TEST_SOURCES})
    target_include_directories(openrs_tests PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/alg"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    )
    target_link_libraries(openrs_tests PRIVATE
        openrs_core
        Qt6::Widgets
        OpenRS::GDAL
    )
    if(TARGET openrs_alg)
        target_link_libraries(openrs_tests PRIVATE openrs_alg)
    endif()
    if(OPENRS_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(openrs_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(OPENRS_HAS_ONNXRUNTIME)
        target_compile_definitions(openrs_tests PRIVATE OPENRS_HAS_ONNXRUNTIME=1)
        target_link_libraries(openrs_tests PRIVATE OpenRS::ONNXRuntime)
    endif()
    openrs_configure_target(openrs_tests)
    openrs_deploy_onnxruntime_runtime(openrs_tests)

    add_test(NAME openrs_tests COMMAND openrs_tests)

    set(_openrs_test_env_mod "QT_QPA_PLATFORM=set:offscreen")
    if(WIN32)
        if(OPENRS_HAS_ONNXRUNTIME AND EXISTS "${ONNXRUNTIME_BIN_DIR}")
            list(APPEND _openrs_test_env_mod "PATH=path_list_prepend:${ONNXRUNTIME_BIN_DIR}")
        endif()
        if(EXISTS "${GDAL_ROOT}/bin")
            list(APPEND _openrs_test_env_mod "PATH=path_list_prepend:${GDAL_ROOT}/bin")
        endif()
        if(EXISTS "${_openrs_local_qt}/bin")
            list(APPEND _openrs_test_env_mod
                "PATH=path_list_prepend:${_openrs_local_qt}/bin"
                "QT_PLUGIN_PATH=set:${_openrs_local_qt}/plugins"
                "QT_QPA_PLATFORM_PLUGIN_PATH=set:${_openrs_local_qt}/plugins/platforms"
            )
        endif()
        if(EXISTS "${GDAL_ROOT}/share/proj")
            list(APPEND _openrs_test_env_mod "PROJ_DATA=set:${GDAL_ROOT}/share/proj")
        endif()
        if(EXISTS "${GDAL_ROOT}/apps/gdal/share/gdal")
            list(APPEND _openrs_test_env_mod "GDAL_DATA=set:${GDAL_ROOT}/apps/gdal/share/gdal")
        endif()
    endif()
    set_tests_properties(openrs_tests PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        ENVIRONMENT_MODIFICATION "${_openrs_test_env_mod}"
    )
endif()

# ---------------------------------------------------------------------------
# Quantitative Multi-Core & AI/OGR Benchmark Suite
# ---------------------------------------------------------------------------
file(GLOB BENCH_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/*.h"
)
if(BENCH_SOURCES)
    add_executable(openrs_bench ${BENCH_SOURCES})
    target_include_directories(openrs_bench PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/alg"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/core"
    )
    target_link_libraries(openrs_bench PRIVATE
        openrs_core
        Qt6::Widgets
        OpenRS::GDAL
    )
    if(TARGET openrs_alg)
        target_link_libraries(openrs_bench PRIVATE openrs_alg)
    endif()
    if(OPENRS_ENABLE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(openrs_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(OPENRS_HAS_ONNXRUNTIME)
        target_compile_definitions(openrs_bench PRIVATE OPENRS_HAS_ONNXRUNTIME=1)
        target_link_libraries(openrs_bench PRIVATE OpenRS::ONNXRuntime)
    endif()
    openrs_configure_target(openrs_bench)
    openrs_deploy_onnxruntime_runtime(openrs_bench)
endif()
