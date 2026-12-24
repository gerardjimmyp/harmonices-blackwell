cmake_minimum_required(VERSION 3.20)
project(BlackwellCosmos VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

  add_executable(BlackwellCosmos MACOSX_BUNDLE src/main_macos_metal.mm)
  target_compile_options(BlackwellCosmos PRIVATE -O3 -fobjc-arc -Wall -Wextra)
  target_link_libraries(BlackwellCosmos PRIVATE
    "-framework Cocoa"
    "-framework Metal"
    "-framework QuartzCore"
    "-framework AudioToolbox"
  )
  set_target_properties(BlackwellCosmos PROPERTIES
    MACOSX_BUNDLE_BUNDLE_NAME "Blackwell Cosmos"
    MACOSX_BUNDLE_GUI_IDENTIFIER "app.harmonices.blackwell-cosmos"
    MACOSX_BUNDLE_BUNDLE_VERSION "2.0.0"
    MACOSX_BUNDLE_SHORT_VERSION_STRING "2.0.0"
  )

elseif(WIN32)
  add_executable(BlackwellCosmos WIN32 src/main_win32.cpp)
  if(MSVC)
    target_compile_options(BlackwellCosmos PRIVATE /O2 /W3 /permissive-)
  else()
    target_compile_options(BlackwellCosmos PRIVATE -O3 -Wall -Wextra)
  endif()
  target_link_libraries(BlackwellCosmos PRIVATE user32 gdi32 opengl32 winmm)

else()
  find_package(X11 REQUIRED)
  find_package(Threads REQUIRED)
  add_executable(blackwell-cosmos src/main.cpp)
  target_compile_options(blackwell-cosmos PRIVATE -O3 -Wall -Wextra)
  target_include_directories(blackwell-cosmos PRIVATE ${X11_INCLUDE_DIR})
  target_link_libraries(blackwell-cosmos PRIVATE ${X11_LIBRARIES} ${CMAKE_DL_LIBS} Threads::Threads m)
endif()

