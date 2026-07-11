cmake_minimum_required(VERSION 3.15...3.26)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

set(CMAKE_SWIG_OUTDIR ${SKBUILD_PLATLIB_DIR}/faiss)

add_subdirectory(faiss/faiss/python)

install(TARGETS swigfaiss DESTINATION faiss)

if(FAISS_OPT_LEVEL STREQUAL "avx2")
    install(TARGETS swigfaiss_avx2 DESTINATION faiss)
elseif(FAISS_OPT_LEVEL STREQUAL "avx512")
    install(TARGETS swigfaiss_avx512 DESTINATION faiss)
elseif(FAISS_OPT_LEVEL STREQUAL "sve")
    install(TARGETS swigfaiss_sve DESTINATION faiss)
endif()

configure_file(faiss/faiss/python/__init__.py ${SKBUILD_PLATLIB_DIR}/faiss/__init__.py COPYONLY)
configure_file(faiss/faiss/python/class_wrappers.py ${SKBUILD_PLATLIB_DIR}/faiss/class_wrappers.py COPYONLY)
configure_file(faiss/faiss/python/gpu_wrappers.py ${SKBUILD_PLATLIB_DIR}/faiss/gpu_wrappers.py COPYONLY)
configure_file(faiss/faiss/python/extra_wrappers.py ${SKBUILD_PLATLIB_DIR}/faiss/extra_wrappers.py COPYONLY)
configure_file(faiss/faiss/python/array_conversions.py ${SKBUILD_PLATLIB_DIR}/faiss/array_conversions.py COPYONLY)
file(COPY faiss/contrib DESTINATION ${SKBUILD_PLATLIB_DIR}/faiss/)
# Upstream v1.14.3+ installs its own loader.py via install(FILES) which runs
# after configure-time copies. Declare our overrides as install rules after
# add_subdirectory so they execute later and win.
install(FILES faiss/faiss/python/loader.py DESTINATION faiss RENAME _loader.py)
install(FILES runtime/cuda_preload.py DESTINATION faiss RENAME loader.py)

# FAISS_CUDA_PKG selects which packages/<dir>/_preload_library.json gets baked
# into the wheel. Allow an env-var override; otherwise derive from the detected
# CUDA toolkit major. The override is essential when the scikit-build-core
# sub-cmake picks up a different CUDA than the one used to build libfaiss
# (e.g. system-default CUDA 11.x lurking in PATH).
if(DEFINED ENV{FAISS_CUDA_PKG})
    set(FAISS_CUDA_PKG "$ENV{FAISS_CUDA_PKG}")
else()
    find_package(CUDAToolkit REQUIRED)
    string(REGEX MATCH "^([0-9]+)" CUDA_MAJOR_VERSION ${CUDAToolkit_VERSION})
    set(FAISS_CUDA_PKG "cuda${CUDA_MAJOR_VERSION}")
endif()

configure_file(packages/${FAISS_CUDA_PKG}/_preload_library.json ${SKBUILD_PLATLIB_DIR}/faiss/_preload_library.json COPYONLY)
