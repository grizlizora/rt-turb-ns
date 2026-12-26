cmake_minimum_required(VERSION 3.20)
project(rt_turb_cpp_bridges LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_library(RT_TURB_LIB NAMES rt_turb PATHS "${CMAKE_CURRENT_SOURCE_DIR}/../target/release" REQUIRED)
set(RT_TURB_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../crates/rt-turb-cabi/include")

add_library(rt_turb_precice_bridge OBJECT precice_adapter.cpp)
target_include_directories(rt_turb_precice_bridge PUBLIC "${RT_TURB_INCLUDE}")
target_link_libraries(rt_turb_precice_bridge PUBLIC "${RT_TURB_LIB}")

add_library(rt_turb_catalyst2_bridge OBJECT catalyst2_adapter.cpp)
target_include_directories(rt_turb_catalyst2_bridge PUBLIC "${RT_TURB_INCLUDE}")
target_link_libraries(rt_turb_catalyst2_bridge PUBLIC "${RT_TURB_LIB}")

find_package(precice QUIET)
if(precice_FOUND)
    target_compile_definitions(rt_turb_precice_bridge PUBLIC RT_TURB_HAVE_PRECICE=1)
    target_link_libraries(rt_turb_precice_bridge PUBLIC precice::precice)
endif()

find_package(catalyst QUIET)
if(catalyst_FOUND)
    target_compile_definitions(rt_turb_catalyst2_bridge PUBLIC RT_TURB_HAVE_CATALYST2=1)
    target_link_libraries(rt_turb_catalyst2_bridge PUBLIC catalyst::catalyst)
endif()
